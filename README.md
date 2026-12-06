# Sublayer

**Create, assemble and preview OpenUSD scenes through a visual, non-destructive node graph.**

Sublayer is an **open-source Windows desktop app** for connecting USD assets, scene layouts, materials and creative tools. Keep your original files in place, preview scenes with Hydra renderers, and use explicit workflows to move between Blender, Substance 3D Painter and USD.

[**Download for Windows**](https://github.com/ruchirlives/Sublayer/releases) · [**15-minute quickstart**](docs/QUICKSTART.md) · [**Node & feature guide**](features.md) · [**Report a problem**](https://github.com/ruchirlives/Sublayer/issues/new/choose) · [**Contribute**](CONTRIBUTING.md)

> **Before installing:** Check the latest release for an attached Windows installer. First-run setup downloads the OpenUSD/Storm runtime separately; NVIDIA Omniverse RTX is optional. Sublayer is evolving, and some advanced workflows are experimental or headless-tested rather than fully desktop-verified. [Read setup and limitations](#installation).

![Sublayer node graph and viewport](media_1795825394713_93521c1d.jpg)

### What you can do

- **Build USD scenes visually:** Connect Source, Transform, Instancer, Scatter and Output nodes without overwriting source assets.
- **Preview with multiple renderers:** Use Storm for interactive rasterised preview, Aurora for path tracing, or optional NVIDIA Omniverse RTX.
- **Bridge creative tools:** Use documented Blender handoff and publishing workflows and the Substance 3D Painter bridge.
- **Author and bind materials:** Work with MaterialX and a UsdPreviewSurface fallback, while checking renderer-specific limits.
- **Animate USD prims and Scatter points:** Assign Spin, Orbit, Linear, Flock, or trusted Python plugin motion to prim paths and patterns. [Animation node and plugin guide](ANIMATION_NODE_IMPLEMENTATION.md)
- **Automate USD operations:** Use the local MCP server for headless inspection, composition and rendering.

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

> See the [**Complete Node Catalogue & Feature Guide**](features.md) for a full table of all 27 nodes, what they can do, and common use cases.

- **Non-Destructive USD Node Graph**: Compose scenes with `Source`, `Transform`, `Group`, `Restructure` (non-destructively move/reorganize prims into target `Scope` or `Xform` subfolders via anonymous references and wildcard queries), `Delete`, `Scatter`, `Asset Override`, and `Output` nodes. Projects save to a single `.sublayer` / `.orchflow` JSON file that links external USD, texture, and DCC files in place without copying or mutating originals.
- **Transform placement**: **Snap origin to centre** puts the pivot at the centre of the filtered input bounds at the current frame and preserves the geometry's placement. Preview the Transform node and use **Pick surface position** to move its pivot and affected geometry to a visible surface.
- **Instancer node**: Place multiple instances of a source USD asset with per‑instance transforms, selection, duplicate, delete, and undo/redo. Supports viewport drag‑and‑drop and numeric entry.
- **Scatter node**: Generate large numbers of instances automatically using grid, radial, or custom distributions, with optional randomization of position, rotation, scale, and seed. Ideal for foliage, crowds, and debris.
- **Megascans / Fab integration**: Browse, download, and import assets from Quixel Megascans/Fab Library directly into the central library. Drag assets onto the canvas to create Instancer or Scatter nodes, with automatic texture/material linking via MaterialX.
- **Multi-Renderer Hydra Viewport**:
  - **OpenUSD Storm**: Upstream Hydra Storm rasterized viewport. The preview keeps drawing supported parts of the scene when a shader fails and reports the affected prims. Storm uses fallback shading where possible and skips draw batches that still fail.
  - **Autodesk Aurora (`hdAurora`)**: Open-source DirectX 12 DXR / Slang path-traced Hydra delegate (bundled in the Windows installer).
  - **NVIDIA Omniverse RTX (`ovrtx` / `ovstage`)**: Optional isolated RTX path-traced renderer.
  - Interactive orbit/pan/dolly, transform & camera gizmos, prim selection/isolation, scene overview, and GPU cache controls (`Reload stage`, `Flush GPU`).
- **Materials & Shading**: `MaterialX` authoring (Standard Surface with `UsdPreviewSurface` fallback, procedural shading rules, `.mtlx` export) and `Material Bind` nodes, with selective Auto/Scene/Solid material preview diagnostics for missing shader assets.
- **Hair, Fur, Cloth & Character Tools**: `Hair` node (NVIDIA Warp GPU physics simulation and guide-based interactive grooming), `Fur` node (procedural & existing-groom fur with barycentric surface binding, texture-driven density/length/width/clump/frizz/bend parameters, and interactive 3D-to-UV mask painting), `Cache Sculptor` (`cache_edit` for cloth physics brushing and full‑garment GPU cloth simulation), and `Character` nodes.
- **MetaHuman DNA source**: Select a head or body `.dna` and LOD. Epic OpenRigLogic reads legacy and UE 5.6+ DNA into anonymous USD meshes with UV seams, normals, skeleton rest/bind transforms, skin weights and sparse blend shapes. Original DNA stays linked in the registry. Facial RigLogic/body correctives are not evaluated; textures, materials, grooms and clothes are separate assets.
- **Pose node & Live Pose Editing**: Load USD or BVH motion in Source nodes, connect the motion and the target rig to Pose, and use **Scan inputs** to add an upstream animation. USD assignment uses compatible joint paths. For BVH, pick a common humanoid or MetaHuman body profile, or map joints manually and save or exchange custom rig profiles as JSON. Review the mapped paths before applying them. Pose supports clip playback, fixed-frame sampling, viewport bone editing, and live pose updates in Omniverse RTX. External motion files stay linked in place.

For BVH, set source units, orientation and an optional zero-based calibration frame on the Pose library entry. Each target skeleton mapping has independent horizontal and vertical motion scales. **In place** keeps vertical motion. **Preserve distance** uses the selected source units. **Scale to character** uses a mapped leg's rest length to scale pelvis travel. BVH retargeting preserves target bone lengths and uses forward kinematics. Profiles can describe extra joints with custom roles. Foot locking and automatic motion distribution across mismatched chains remain future work.
- **Lighting, Cameras, Fog & PostFX**: `Light` (with physical light units and interactive viewport light overlays/gizmos), `HDRI`, `Camera`, `Fog` (atmospheric haze and OpenVDB density shading in RTX; see [Fog node](#fog-node)), and `PostFX` nodes (tone mapping including ACES, Hable Filmic, Heji‑Hable ALU, Reinhard, and Iray, plus color grading and per‑channel RGB controls).
- **Procedural Editor & Animation**: Build node-based MaterialX graphs and frame-driven scene parameter drivers with `Project Variables` and UDIM textures (see [Procedural Editor](#procedural-editor)), and animate USD prims or Scatter points with `Animation` nodes (Spin, Orbit, Linear, Flock, or Python plugins; see [Animation node guide](ANIMATION_NODE_IMPLEMENTATION.md)).
- **AI Image & Video Workflows**: Run local or Comfy Cloud **ComfyUI** workflows and direct **MAGI-2** (Sand.ai) video generations from the graph, with viewport camera first/last frame capture (see [ComfyUI workflows](#comfyui-workflows) and [MAGI-2 via Sand.ai](#magi-2-via-sandai)).
- **DCC & Application Round Trips**:

![Additional screenshot](Screenshot%202026-11-29%20105427.jpg)
  - **Blender**: Importer & `Application` round trips with explicit handoff export, reversible coordinate/axis conversion snapshots, baseline comparison, selective sparse adjustment publishing, upstream reconciliation, and MaterialX node‑tree extraction.
  - **Substance 3D Painter 2023+**: One‑click `sublayer_bridge` plugin installation, creating/opening `.spp` projects directly from a handoff USD, and exporting/syncing painted PBR textures back into Sublayer as a MaterialX layer (`sp_materials.py`).
  - **ZBrush**:
    - Direct binary **`.goz` (GoZ) Source node** support: parses multi‑SubTool `.goz` streams into in‑memory OpenUSD stages with triangles/quads, UVs (`st`), Polypaint (`displayColor`), Mask (`primvars:zbrush_mask`), Polygroups (`primvars:zbrush_polygroup` & `UsdGeom.Subset`), and Diffuse/Normal/Displacement textures (`UsdPreviewSurface`).
    - **`Application` node round trips**: Reopen `.zpr` / `.ztl` native projects directly, and run manual baseline/edited round trips via USD, polygon OBJ, or Alembic (`.abc`) with explicit prim correspondence mapping (handling renamed roots and local‑origin offsets), topology/vertex checks, reversible coordinate/unit snapshots, and selective sparse adjustments that preserve incoming USD materials.
  - **Marvelous Designer**:
    - **Live MD Bridge** (`scripts/md_bridge/`): Export upstream avatars in millimetres (`0.001 m/unit`) as a **30‑frame Pose Ramp (`.abc`, 0→30f)** from rest pose into the current pose or as a **Static Avatar (`.obj`)**, with one‑click copy of `sublayer_pull_avatar.py` to import directly into an open MD session.
    - **Native projects & Garment Pull**: Reopen `.zprj` / `.zpac` projects directly. Use `sublayer_send_garment.py` for a rest OBJ with PBR maps. After recording a garment simulation, run `sublayer_send_garment_alembic.py` and refresh **Pull Garment**. Choose the existing meshes to replace and set **Start frame**. The Alembic supplies the mesh, UVs and animation. Sublayer reuses a shared material or matches materials by mesh and face-set name. An explicit material can be applied to all Alembic meshes.
- **Local MCP Server**: `sublayer-mcp` exposes headless USD inspection, stage composition, and rendering over stdio.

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

Sublayer is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [`LICENSE`](LICENSE) for the full license text.

### Licensing Caveats & Third‑Party Runtimes

1. **NVIDIA Omniverse RTX Linking Exception ([`LICENSE-EXCEPTION.md`](LICENSE-EXCEPTION.md))**:
   - Under GNU GPLv3 Section 7, an additional permission is granted to combine or link Sublayer with the external proprietary NVIDIA Omniverse RTX runtime libraries (`ovrtx` and `ovstage`).
   - Those proprietary libraries are **not** included in this repository or in the prebuilt Windows installer; end users must obtain them separately under NVIDIA's license terms.
2. **Autodesk Aurora (`hdAurora`)**:
   - The Windows installer stages the open‑source Autodesk Aurora Hydra delegate (`scripts/bundle-windows.ps1`) and explicitly removes proprietary NVIDIA MDL SDK DLLs (`libmdl_*.dll`) before packaging.
3. **External Optional Runtimes**:
   - OpenUSD, `uv`, Python packages, and optional NVIDIA packages installed via `scripts/installer-runtimes.ps1` are downloaded directly by the user from their respective official upstream sources and remain governed by their own licenses.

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

Storm and Aurora show a renderer limitation message. Fog was checked with real OpenUSD composition and headless RTX rendering on RTX 3090 (including the [OpenVDB smoke sample](https://www.openvdb.org/download/)); desktop controls still require manual acceptance. NVIDIA's [simple fog documentation](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_common.html#simple-fog) describes the atmospheric approximation.
