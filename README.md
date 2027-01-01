# Sublayer

**Create, assemble and preview OpenUSD scenes through a visual, non-destructive node graph.**

Sublayer is an **open-source Windows desktop app** for connecting USD assets, scene layouts, materials and creative tools. Keep your original files in place, preview scenes with Hydra renderers, and use explicit workflows to move between Blender, Substance 3D Painter and USD.

[**Download for Windows**](https://github.com/ruchirlives/Sublayer/releases) · [**15-minute quickstart**](docs/QUICKSTART.md) · [**Node & feature guide**](features.md) · [**Report a problem**](https://github.com/ruchirlives/Sublayer/issues/new/choose) · [**Contribute**](CONTRIBUTING.md)

> **Before installing:** Check the latest release for an attached Windows installer. First-run setup downloads the OpenUSD/Storm runtime separately; NVIDIA Omniverse RTX is optional. Sublayer is evolving, and some advanced workflows are experimental or headless-tested rather than fully desktop-verified. [Read setup and limitations](#installation).

![Sublayer node graph over an Omniverse RTX character preview](sublayer-hero.png)

### What you can do

- Assemble a shot from Blender scenes, USD assets, and linked Sublayer projects. Pin the finished view while editing an upstream node, cache heavy sources to USD, or extract downstream branches into linked sub-projects.
- Assemble and pose characters with body rigs and MetaHuman RigLogic facial controls, sculpt anatomy with rig-weighted brushes and Z-Anatomy fitting, groom hair with spline locks and Guided strands presets, and drape or brush cloth with GPU simulation.
- Build MaterialX and GlobalSkin looks, project parallax backdrops, light the scene with volumetric fog or Silk Wisps, and preview in Storm, Autodesk Aurora, or NVIDIA Omniverse RTX—including Hybrid Shaded/Clay/Wireframe viewport blending.
- Bring painted textures and garment simulations back into the graph while keeping native projects and source assets linked.

**New here?** Start with [Source → Transform → Output](docs/QUICKSTART.md) and save a `.sublayer` project. It links external USD, textures and native DCC projects instead of copying them.

### Who it's for

USD-curious 3D artists, technical artists and small studios working across applications. Sublayer complements existing DCC tools; it is **not a replacement for Blender, Houdini or a production pipeline**.

### Under the hood

Built with Tauri 2, React/TypeScript (React Flow), Rust and upstream OpenUSD. Licensed GPL-3.0-or-later, with separately installed optional proprietary render runtimes as described below.

## Screenshots

![Sublayer screenshot 1](Screenshot%202026-11-28%20141208.jpg)

![Sublayer screenshot 2](Screenshot%202026-11-28%20141645.jpg)

![Sublayer screenshot 3](Screenshot%202026-11-28%20141847.jpg)

## Features

Import a Blender character, pose it, and groom its hair on the posed scalp. Bring Substance Painter textures into that same scene, then pin the lit output in RTX while you adjust an upstream node. Each step has its own preview and the source files stay linked in place. [Node & feature guide](features.md)

### Assemble scenes without copying assets

- **Compose OpenUSD stages.** Link USD, Alembic, OpenVDB, GoZ, and other Sublayer projects. Combine branches while preserving USD references and instance sharing. Save the graph and dependency links in one `.sublayer` project file with `Ctrl+S`, automatic rotating backups (`.1.sublayer.bak`–`.3.sublayer.bak`), and **Recover backup**.
- **Cache sources and split graphs.** Convert slow or linked Source nodes into an explicit local USD cache (**Convert to USD**, **Reconvert**, **Delete cache**) without mutating originals. Extract a node and its downstream branch into a separate linked `.sublayer` project.
- **Edit the scene hierarchy.** Move, group, rename, or remove matching prims in a branch. Replace a prim's content while keeping its placement. Use Asset Override to relink missing textures for the affected branch.
- **Transform selected objects.** Preview a Transform node and click an object in Scene mode to edit it at its USD pivot. The first gizmo edit adds its exact path to the target table. Select rows to outline their objects and edit them with one gizmo. Multi-row edits save as a combined entry. Clear the selection to transform the whole scene.
- **Dress sets at scale.** Place shared instances by hand or populate a scene with Scatter. Drag assets from the [Fab library](#fab-browser-and-central-asset-library) into the graph and link their MaterialX textures.

### Pose, groom, and simulate characters

- **Build a rigged character.** Import supported [MetaHuman](https://www.unrealengine.com/en-US/metahuman) head or body DNA at a chosen LOD with skeletons, skin weights, and sparse blend shapes (requires your own separately obtained MetaHuman DNA files—no proprietary MetaHuman assets are included with Sublayer), and project portrait textures onto head UVs with the **Warp Matcher**. Assemble body, clothes, and grooms in Character with skeleton merging, joint attachments, and **exploded-view** preview.
- **Pose by hand or use motion.** Edit bones in the RTX viewport, dial **MetaHuman RigLogic facial expressions** (expression, eye/gaze, and viseme controls and presets), apply compatible USD animation, or retarget BVH with a humanoid, MetaHuman, or custom joint map. Control pelvis travel and vertical motion per skeleton. Animate scene prims or Scatter points with built-in motion and trusted Python plugins. [Animation guide](ANIMATION_NODE_IMPLEMENTATION.md)
- **Keep grooms with the character.** Bind strand roots to a deforming surface, draw eyebrows, eyelashes, and mirrored hair locks/braids with spline grooming, comb with interactive brushes, and run static or animated NVIDIA Warp simulation. Style evaluated guides with **Guided strands (Hair post FX)** presets (**Dreads**, **Waves**, **Curls**, **Fill**) and toggle **Preview FX** in the native RTX grooming window. Generate fur and paint density or length masks on its surface. [Hair node guide](docs/hair_node.md)
- **Sculpt anatomy and simulate cloth.** Use **Cache Sculptor** to brush cloth folds and intersections, run GPU cloth simulation, or **Drape to Pose** from bind/transfer pose to a posed character. Sculpt characters with rig-weighted **Muscle**, **Fat**, **Bone**, and **Cartilage** anatomy brushes (with rest-pose mirroring), volumetric Newton tissue simulation, and automatic **Z-Anatomy** skeleton/soft-tissue fitting with in-memory écorché overlays.

### Develop materials, lighting, and shots

- **Author MaterialX and skin looks.** Build Standard Surface materials with a `UsdPreviewSurface` fallback, external textures and UDIMs, and per-rule base-color tint/exposure or MDL surface-input overrides. Assign looks by prim path or pattern, preserve incoming bindings where appropriate, and export `.mtlx` files. Use **[GlobalSkin](https://globalskin.xyz/)** for character skin shading (tint, AO, and head makeup controls for shadow/blush, lip tint, and eyeliner) while preserving distinct eye and eyelash material subsets—requires a separate user installation of the proprietary GlobalSkin add-on (no proprietary files are included with Sublayer).
- **Drive the scene procedurally.** Use the [Procedural Editor](#procedural-editor) to build shaders and drive Transform, Light, Scatter, and linked-project variables from graph parameters or the current frame.
- **Set up the shot.** Place USD lights with physical units, add HDRI lighting, cameras, and **Background Plane** backdrops (flat or 3-surface **Parallax** projection with camera alignment and Box/Card projection shapes), and grade the viewport with tone mapping and color controls. NVIDIA RTX supports [atmospheric haze, OpenVDB density volumes, procedural smoke, and Silk Wisps](#fog-node).
- **Choose a renderer for the task.** Use upstream OpenUSD Storm for interactive rasterization, bundled Autodesk Aurora for DXR path tracing, or optional NVIDIA Omniverse RTX for real-time and path-traced previews—including progressive **RTX Path Tracing** sample accumulation on Output and interactive **Hybrid** viewport blending between Shaded, Clay, and Wireframe passes. Pin a node, isolate prims, and inspect missing shader assets in the viewport.

### Connect your DCC tools

| Tool | Workflow |
| --- | --- |
| **Blender** | Import linked scenes with supported Cycles and Octane material conversion to MaterialX. Quickstart prepares a USD handoff, Blend and unedited baseline. Save edits in Blender, then use Fetch Edits from Blender to export with matching settings. Review changes and select new objects before applying sparse live adjustments over the upstream scene. |
| **Substance 3D Painter** | Create or reopen an `.spp` project through the bridge and pull painted PBR textures into the graph as MaterialX while retaining the upstream scene and pose. |
| **Marvelous Designer** | Send a static avatar or 30-frame pose ramp and pull an OBJ garment or simulated Alembic back onto selected meshes. Preserve or match materials when replacing garment geometry. |
| **ZBrush** | Import multi-SubTool GoZ files with UVs, Polypaint, masks, and Polygroups. Reviewed manual USD, OBJ, or Alembic round trips support explicit correspondence and topology checks. |

### Deliver and automate

Export the composed USD when ready. Send captured camera frames into linked [ComfyUI workflows](#comfyui-workflows) or [MAGI-2 video generation](#magi-2-via-sandai). Use the local `sublayer-mcp` server for headless USD inspection, graph composition, rendering, and live desktop project control (adding sources and managing Character assemblies) over stdio.

![Sublayer scene preview](Screenshot%202026-11-29%20105427.jpg)

---

## Installation

### Option 1: Prebuilt Windows Installer (Recommended)

1. Download the latest `Sublayer_*_x64-setup.exe` installer from the [GitHub Releases](https://github.com/ruchirlives/Sublayer/releases) page.
2. Run the installer. It installs **Sublayer** and the bundled **Autodesk Aurora** Hydra delegate (`renderers/aurora`).
3. At the end of installation (or anytime from the Start Menu via **Sublayer Runtime Setup**), the optional runtime wizard (`scripts/installer-runtimes.ps1`) lets you install:
   - **`uv`** (Python & package manager)
   - **OpenUSD 25.08 + Hydra Storm** (required for 3D USD evaluation and Storm rendering — downloaded directly from NVIDIA's official OpenUSD release with SHA‑256 verification)
   - **NVIDIA Omniverse RTX** (optional, for RTX GPUs — installs `ovrtx` and `ovstage` into an isolated Python 3.12 environment)

### Option 2: Building from Source (Windows)

Local development assets live under `I:/AI/Sublayer`. The `build`,
`renderers`, `packages`, and `test-assets` folders hold the build output,
renderer runtimes, shared Python packages, and test fixtures. The Codex
stdio server is named `sublayer` and runs `build/debug/sublayer-mcp.exe`.
Existing `.orchflow` projects and `ORCHFLOW_*` runtime overrides remain supported.

#### Prerequisites

- **Node.js & npm** (for the React + TypeScript + Vite frontend)
- **Rust & Cargo** (`edition = "2024"`, Tauri v2 desktop backend, Windows WebView2 & MSVC build tools)
- **Python + OpenUSD** (for the USD graph, MaterialX, simulation, and Hydra viewport workers)
- **Optional: NVIDIA Omniverse RTX (`ovrtx` / `ovstage`)** (for RTX path‑traced viewport rendering)

#### 1. Install Frontend Dependencies

```powershell
npm install
```

#### 2. Configure OpenUSD / Hydra Python Environment

The Rust backend launches the primary USD worker using:

- `ORCHFLOW_PYTHON` — Path to the Python executable (defaults to `python` on `PATH`)
- `ORCHFLOW_USD_ROOT` — Path to your OpenUSD installation root (adds `lib/python` to `PYTHONPATH`, `bin`/`lib` to `PATH`, and defaults `PXR_MTLX_STDLIB_SEARCH_PATHS` to `libraries`)

Example (PowerShell):

```powershell
$env:ORCHFLOW_PYTHON = "path\\to\\python.exe"
$env:ORCHFLOW_USD_ROOT = "I:\\AI\\Sublayer\\OpenUSD-runtime\\25.08"
```

> **Note:** For `.abc` (Alembic) source stages when `usdAbc` is not in the primary OpenUSD build, `worker/usd_graph.py` can invoke an imaging runtime via `ORCHFLOW_IMAGING_PYTHON` or `.venv-imaging\Scripts\python.exe`.

#### 3. Optional: Configure NVIDIA Omniverse RTX (`ovrtx`)

RTX Real-Time can retain one inactive populated scene for same-size Source, Blender and directly connected HDRI preview switches when GPU memory headroom is available. The worker falls back to normal population when the scene cannot be reused.

Omniverse RTX runs in a separate isolated Python environment (`.venv-ovrtx`) to avoid ABI or symbol collisions with upstream OpenUSD / Hydra:

1. Create `.venv-ovrtx` at the repository root (or point `ORCHFLOW_OVRTX_PYTHON` to an existing Python executable):

```powershell
python -m venv .venv-ovrtx
.\.venv-ovrtx\Scripts\Activate.ps1
pip install numpy pillow
```

2. Install the `ovrtx`, `ovstage`, and OpenUSD (`pxr`) packages into `.venv-ovrtx` according to your Omniverse RTX SDK distribution.
3. Point `ORCHFLOW_OVRTX_ROOT` to the external Omniverse RTX runtime directory containing `runtime.json` (defaults to `I:/AI/Sublayer/renderers/ovrtx`).

#### 4. Build, Launch & Bundle

- **Build and launch debug app** (builds the frontend, `Sublayer.exe`, and `sublayer-mcp.exe` to `I:/AI/Sublayer/build/debug/`):

```powershell
.\scripts\build-and-launch.ps1
```

- **Build only**:

```powershell
.\scripts\build.ps1
```

- **Build Windows NSIS installer** (stages open‑source Autodesk Aurora if present and outputs the setup `.exe` under `$env:CARGO_TARGET_DIR\release\bundle\nsis\`):

```powershell
.\scripts\bundle-windows.ps1
```

- **Development & tests**:
  - Frontend dev server: `npm run dev`
  - Frontend build: `npm run build`
  - Frontend tests: `npm test`
  - Rust tests: `cargo test --manifest-path src-tauri/Cargo.toml`

---

## License & Caveats

Copyright (C) 2026 Ruchir Shah

Sublayer is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [`LICENSE`](LICENSE) for the full license text.

### Licensing Caveats & Third‑Party Runtimes

1. **NVIDIA Omniverse RTX Linking Exception ([`LICENSE-EXCEPTION.md`](LICENSE-EXCEPTION.md))**:
   - Under GNU GPLv3 Section 7, an additional permission is granted to combine or link Sublayer with the external proprietary NVIDIA Omniverse RTX runtime libraries (`ovrtx` and `ovstage`).
   - Those proprietary libraries are **not** included in this repository or in the prebuilt Windows installer; end users must obtain them separately under NVIDIA's license terms.
2. **Autodesk Aurora (`hdAurora`)**:
   - The Windows installer stages the open‑source Autodesk Aurora Hydra delegate (`scripts/bundle-windows.ps1`) and explicitly removes proprietary NVIDIA MDL SDK DLLs (`libmdl_*.dll`) before packaging.
3. **External Optional Runtimes**:
   - OpenUSD, `uv`, Python packages, and optional NVIDIA packages installed via `scripts/installer-runtimes.ps1` are downloaded directly by the user from their respective official upstream sources and remain governed by their own licenses.
4. **GlobalSkin ([globalskin.xyz](https://globalskin.xyz/))**:
   - The **GlobalSkin** node links textures in place from a user's own separately installed proprietary GlobalSkin Blender add-on folder.
   - No proprietary GlobalSkin files or textures are included in this repository or in the prebuilt Windows installer; users must obtain and install GlobalSkin separately under its own license.
5. **MetaHuman ([unrealengine.com/metahuman](https://www.unrealengine.com/en-US/metahuman))**:
   - The **MetaHuman** node links user-supplied MetaHuman `.dna` files and textures in place.
   - No proprietary MetaHuman files, DNA assets, or textures are included in this repository or in the prebuilt Windows installer; users must obtain them separately under Epic Games' license terms.

## Fab Browser and central asset library

Configure **Applications → Megascans / Fab library**, then save the application settings. Library paths and multiple external‑browser Downloads folders live in the shared `applications.json`. On first use Sublayer detects `I:\\EpicGames\\Megascans` if it exists and the Windows Downloads known folder, including relocated folders.

**◈ Megascans / Fab** opens the local library panel. **Fab Browser** opens a separate embedded browser with a persistent WebView2 login profile, navigation buttons, and the configured download location. Sign in yourself and complete any site verification in that window. Use Fab's own Download button and format picker. Fab has no public download API.

Completed embedded‑browser downloads are redirected into the central library, indexed, and added to the graph. An unambiguous pending listing drop is filled first. External‑browser Downloads folders and files placed directly in the library root are watched while a canvas listing drop is pending or Fab Browser is open.

Rescan discovers custom nested folders up to six levels deep. Loose ZIPs are safely extracted beside the archive, which is retained. Existing extraction folders are preserved. Asset folders retain their variations, previews, and shared texture links. No project asset copies are created.

Desktop acceptance remains manual: sign in and download an asset in Fab Browser, confirm library indexing and a selected graph node, drag a Fab listing card onto the canvas, save library settings in Applications, and Rescan an extracted asset in a nested custom folder.

## Procedural Editor

Open **Procedural Editor** from the top bar, or use the **Procedural** tab within MaterialX. The window is draggable by its header and resizable. Canvas nodes and palette cards share category colors. In **Math & Color**, use **Combine Vector 3** to assemble scalar X, Y, and Z inputs and **Split Vector 3** to expose the three components as separate scalar outputs. Both nodes work in material graphs and in scalar parameter drivers built from uniform inputs.

- Alt-drag a node to detach it and reconnect compatible neighbors. Alt-drop it on a wire to insert it. You can also drag a palette card onto a wire to insert it or onto a node to connect it downstream. Right-click a wire and choose **Remove edge**.
- Connect **Current Frame** to update a driver as the timeline advances or scrubs. A single branch can feed MaterialX inputs and supported scene parameters. **Parameter Output** supports Transform axes, Light intensity scale, Scatter count and seed, and variables on linked Sublayer Sources. Choose Replace, Multiply, Add or Mix against the inspector's base value. Driven fields are highlighted in green.
- Create, rename, edit or delete numeric **Project Variables** below the outliner. Drag the dot vertically, or hold Shift for finer adjustments. The **Project Variable** input reads a value. Each Source that links a Sublayer project can override its variables independently, and a parent graph can drive those overrides.
- **Texture 2D** samples a linked image using the material's default UV coordinates or a connected UV input. Choose sRGB or Raw. Pick a UDIM tile in Texture 2D or in a regular MaterialX texture slot to author the tile pattern in USD or exported MaterialX. Tile files remain external. Tile sampling depends on the render delegate.
- RTX playback can reuse the populated scene for compatible frame-driven Transform, Light and MaterialX changes in a static scene. Scenes that need time-sampled or structural evaluation use the normal path.

## ComfyUI workflows

Add **ComfyUI** from the graph toolbar. Enter the API URL and browse for a workflow exported with **Export (API)**. The project links the original JSON through its file registry. Set model options and any server-side media references in ComfyUI before exporting.

Enter a **Prompt** in Sublayer to override a detected workflow prompt. A single editable input is selected automatically. If the workflow exposes several, choose one under **Prompt workflow input**. Leave the field blank to use the prompt from the JSON. Sublayer applies the override when it submits the workflow.

- For prompt-only image or video generation, leave the frame slots empty. Include **Save Image** or **Save Video** for the result you want to display.
- For image-to-image, link or capture a **First frame**. Sublayer can use a single **Load Image** node automatically. For workflows with several image inputs, select the target using **First-frame workflow input**. You can assign a second image with **Last-frame workflow input**.

- For a running ComfyUI server, enter its base URL, such as `http://127.0.0.1:8188`.
- For Comfy Cloud, enter `https://cloud.comfy.org`. The node uses Comfy API v2. Set `COMFY_API_KEY` in the environment used to launch Sublayer. Local Partner workflows can also use this environment variable through a loopback server. Keep the key out of project and workflow files. [Comfy API v2](https://docs.comfy.org/api-reference/v2/overview)
- For MAGI‑2, use a server with the MAGI‑2 Partner nodes and available credits. Include a **Save Video** node and ensure referenced media is available on that server. [MAGI‑2 workflow](https://comfy.org/hub/workflows/magi-2-image-to-video/)

**Queue workflow** submits one job and checks its status automatically. Sublayer creates a unique name from the node name and uses it for supported workflow save nodes. When the job finishes, its supported videos, images, and audio appear in the inspector. Selecting the ComfyUI node also shows its generated image in the canvas, preferring a saved image. Use **Camera view** to return to the pinned or last viewed USD scene. That scene stays visible while the selected ComfyUI node has no completed image. Media stays on the Comfy server, and the latest job is available during the project session. **Check status** refreshes the job manually.

## MAGI-2 via Sand.ai

Add **MAGI-2** from the graph toolbar. Set `SAND_API_KEY` in the environment used to launch Sublayer. The node calls Sand.ai directly. Enter a prompt, or browse for a first frame and optionally a last frame. PNG and JPEG frames appear in the inspector and stay linked at their original paths. Choose a duration, aspect ratio, and whether to generate audio. [Sand.ai API](https://platform.sand.ai/docs/ark-generations/)

**Generate 1080p video** submits one paid generation and shows the task ID. **Check status** loads the video in the inspector when it is ready. You can also paste a previous task ID to resume checking or refresh an expired playback link. **Save MP4** downloads to a new filename you choose and links the result in the project. The price estimate uses Sand.ai's listed US$0.08 per output second. [Sand.ai pricing](https://platform.sand.ai/docs/model-pricing/)

### Capture first and last frames from the camera

Open the scene in the Sublayer viewport and choose the camera and timeline frame. Select **ComfyUI** or **MAGI-2** and click **Capture** under **First frame** or **Last frame**. Capture saves the current camera render at its viewport resolution as a PNG at the path you choose. To reuse a filename, confirm replacement in the Save dialog. The linked image in the inspector updates after the save.

ComfyUI uploads linked frames when you queue the workflow. Sublayer can connect an image to a named first- or last-frame input in a video workflow, including MAGI-2 Image to Video, or replace the image in a selected **Load Image** node. If more than one input could match, choose the intended input in the inspector. Sublayer applies the changes to the submitted graph and keeps the linked workflow JSON at its original path.

## Manual instance placement

Connect a scene to an **Instancer** node and preview its output. Select the node, enter **Scene** mode, and **Alt + left‑drag** an existing object to create one shared USD reference instance. Alt‑drag a created placement to duplicate its transform. A small drag threshold prevents accidental overlapping copies. Clicking a placement selects it for the existing **W / E / R** move/rotate/scale gizmo; **Delete** removes only placements owned by this node. **Escape** cancels a drag and **Undo/Redo** operate on completed gestures.

The inspector defaults to **Ground plane**, preserving starting height along the active Y/Z up axis. Choose Free, X/Y/Z only, or custom axis locks; constraints affect world‑space translation, while rotation/scale remain available. The instance list provides visibility, source prim relinking, numeric transforms and Duplicate/Delete. Numeric coordinates allow explicit placement. **Edit instances** disables/enables these viewport tools; an unrelated pinned preview offers **Preview this node**.

Original objects pass through, geometry/materials remain referenced, and placement records live in the single project JSON. Picking inside an existing USD instance selects its containing instance root. Skeletal/skinned subtrees and individual PointInstancer points are unsupported and report errors. Storm/RTX rendering and picking have headless coverage; desktop gesture feel and large‑scene drag performance still require manual verification.

## Fog node

Connect a scene (including an existing `.vdb` Source) to **Fog**, then preview its output with **NVIDIA RTX**. The inspector separates atmospheric distance/height haze from imported VDB density shading. Both can be enabled independently; bypass disables the entire node. Settings and optional absolute Volume prim targets persist in the one project JSON and participate in Undo/Redo.

Atmospheric controls expose linear color, intensity, distance density/start/end, plane height, height density and falloff. This uses NVIDIA's simple exponential haze approximation, without light scattering. Downstream enabled Fog settings win within the previewed subgraph; disconnected branches do not affect the preview.

For VDB shading use **RTX Path Tracing**. Density multiplier, scattering albedo and anisotropy override only targeted density-volume materials; surface materials remain intact. This first version supports static OpenVDB float `density` grids, not level sets, temperature/fire shading or animated field files. Volume instance proxies are rejected with an editable-input instruction; existing reference sharing is preserved. A Source whose default prim is the Volume itself can remain instanced.

RTX needs an MDL volume boundary rather than a bare USD Volume. Sublayer builds that boundary and resolves the installed SDK's `Volume/OmniVolumeDensity.mdl` only in private preview layers. Auto bounds read bounded metadata from seekable OpenVDB formats 222–224 with supported linear maps. Unsupported maps or missing active-voxel metadata report an error; disable **Automatic VDB bounds** and supply a local center/size. Bounds describe the density grid for preview framing and its boundary; use Transform nodes to reposition/scale the volume. Original USD/VDB files are never changed or copied. Exported USD retains the USD Volume, fields, MDL binding and boundary settings; the generated RTX preview boundary and atmospheric render-product settings are not portable renderer-neutral USD fog.

For localized procedural smoke, open **Volumetric fog (RTX Path Tracing)**, enable volumetric fog and choose **Swirling Smoke Tendrils**, **Low-lying Wispy Mist**, or **Silk Wisps**. Adjust tendril count, fine branches per tendril, thickness, swirl turns, turbulence, seed, phase, density and color. Choose a 64, 128, 256 or 512 voxel resolution. The generator uses tapered curling strands and independently branching filaments with fine density variations. Auto-fit uses visible upstream geometry, or specify a center and size in stage-axis metres. Atmospheric haze has its own enable switch.

**Silk Wisps** adds a translucent two-color ribbon preset with folded volumetric sheets, fine interior density ridges, tapered rims and branching wisps. Set ribbon half-width, twist, edge feathering, filament detail, and independent secondary scattering color/density. The preset uses gold and turquoise by default at 512 resolution; switching the secondary density to zero gives a single-color ribbon effect. The highlights are produced by scattering through the density field and scene illumination. For a clear ribbon look, disable the separate atmospheric haze.

Generated density grids use the isolated OpenVDB writer (run `scripts/setup-vdb-writer.ps1`, or set `SUBLAYER_VDB_PYTHON` to its Python executable). The developer runtime is discovered at `I:/AI/Sublayer/packages/vdb-writer/env/python.exe`. Grids are regenerated from node settings and cached outside the project; source assets remain untouched. Exported USD references those generated VDB files, so preserve the referenced cache files when transferring such an export. The procedural effect is static at the chosen phase.

Storm and Aurora show a renderer limitation message. Fog was checked with real OpenUSD composition and headless RTX rendering on RTX 3090 (including the [OpenVDB smoke sample](https://www.openvdb.org/download/)); desktop controls still require manual acceptance. NVIDIA's [simple fog documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_common.html#simple-fog) describes the atmospheric approximation.
