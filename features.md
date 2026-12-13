# Sublayer — Complete Node Catalogue & Feature Guide

A complete reference to all **27 graph nodes** in Sublayer—what each node can do, its standout capabilities, and common use cases. Every node evaluates non-destructively in memory; external USD, texture, and DCC files remain at their original paths in the shared dependency registry.

---

## 1. Sources & Importers

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Source** (`source`) | Links external `.usd`, `.usda`, `.usdc`, `.usdz`, Alembic (`.abc`), ZBrush binary `.goz` (multi-SubTool meshes, UVs, Polypaint, Mask, Polygroups, textures), OpenVDB (`.vdb`), or another `.sublayer` project in place without copying. Linked `.sublayer` Sources expose per-instance **Project Variable** overrides. | Bringing hero assets, environments, ZBrush sculpts, VDB volumes, or reusable Sublayer sub-assemblies into a scene while keeping original files untouched. |
| **MetaHuman** (`metahuman`) | Reads legacy and UE 5.6+ MetaHuman head or body `.dna` files at a chosen LOD via Epic OpenRigLogic into anonymous USD meshes with UV seams, normals, skeleton rest/bind transforms, skin weights, and sparse blend shapes. | Importing MetaHuman characters directly from `.dna` files into a USD lookdev, posing, grooming, or cloth simulation graph without converting or duplicating the source DNA. |
| **Blender** (`blender`) | Imports a `.blend` file directly into the USD graph with MaterialX node-tree extraction and coordinate/unit handling. | Pulling existing Blender scenes or assets straight into Sublayer for layout, lighting, or Hydra rendering without manual USD export steps. |

---

## 2. Scene Assembly & Hierarchy

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Transform** (`transform`) | Translates, rotates, and scales an upstream scene or branch via numeric inputs, interactive viewport **W / E / R** gizmos, or **Procedural Editor** parameter drivers. Authors transforms outside instanceable references. | Positioning props, scaling imported assets, or animating camera/object motion over time without breaking USD instancing. |
| **Group** (`group`) | Combines multiple upstream branches into one composed USD stage while preserving reference and instance sharing and namespacing only at real multi-input merges. | Assembling characters, environments, props, lights, and FX branches into a single unified scene. |
| **Restructure** (`restructure`) | Non-destructively moves matched prims into target USD `Scope` or `Xform` subfolders using anonymous references, with wildcard matching (e.g. `*Prop*`), drag-and-drop from **Scene Overview**, and optional renaming. | Cleaning up messy imported hierarchies, grouping scattered props under `/Scene/Organized`, or standardizing prim paths before downstream material/animation rules. |
| **Delete** (`delete`) | Non-destructively removes targeted prims from the composed branch output without editing source files. | Stripping unwanted cameras, placeholder geometry, or background meshes from an imported USD asset. |
| **Asset Override** (`assetOverride`) | Opens a scoped dependency grid for connected upstream USD assets. **Relink** and **Find Missing** register replacement paths and author branch-local in-memory overrides without mutating global registry entries. | Fixing broken texture paths on a downloaded asset, or swapping texture sets (e.g. clean vs. weathered) per branch without duplicating the USD file. |
| **Output** (`output`) | Marks the final composed graph output and provides explicit export to a user-selected `.usd`/`.usda` file. | Pinning the final renderable stage for preview and exporting a clean composed USD when ready to deliver or hand off. |

---

## 3. Instancing & Layout

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Instancer** (`instancer`) | Places manual shared-reference instances of an upstream asset. In **Scene** mode, **Alt + left-drag** in the viewport to spawn/duplicate instances with **W / E / R** gizmos, ground-plane or X/Y/Z axis locks, numeric transforms, visibility toggles, and undo/redo. | Set dressing—manually placing rocks, furniture, trees, or Megascans props across a terrain while keeping memory usage low via shared USD instances. |
| **Scatter** (`scatter`) | Automatically distributes large numbers of instances using grid, radial, or custom distributions with randomized position, rotation, scale, and seed. Supports **Procedural Editor** count/seed drivers. | Populating forests, foliage, crowds, debris fields, or procedural arrays that can also be driven by **Animation** nodes. |

---

## 4. Materials & Procedural Shading

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **MaterialX** (`materialx`) | Authors MaterialX Standard Surface shaders with automatic `UsdPreviewSurface` fallback, external texture/UDIM slots, a movable rule editor (simple/regex prim selectors, last-matching precedence), `.mtlx` export, and a **Procedural** node-graph tab. | Lookdev and shading—building PBR or procedural materials across multiple prims, assigning UDIM texture sets, or exporting standalone `.mtlx` files. |
| **Material Bind** (`material_bind`) | Binds authored or existing materials to targeted prims while preserving incoming shader networks and instance sharing (skips instance proxies safely instead of de-instancing). | Assigning lookdev variations or overriding specific sub-prims' materials cleanly downstream in the graph. |

---

## 5. Lighting, Atmosphere, Cameras & PostFX

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Light** (`light`) | Creates or overrides USD lights with physical light units, interactive **viewport light overlays and gizmos**, color/intensity controls, and **Procedural Editor** intensity-scale drivers. | Studio three-point lighting, practical scene lights, and animated flickering or pulsing light rigs. |
| **HDRI** (`hdri`) | Adds dome/environment lighting from an external HDR/EXR image with fast scene reuse in RTX Real-Time preview. | Image-based lighting (IBL) for lookdev turntables and outdoor/interior reflections. |
| **Fog** (`fog`) | Adds independent **Atmospheric** haze (exponential distance/height fog) and **OpenVDB** float `density` volume shading (`OmniVolumeDensity.mdl`, auto bounds, scattering albedo, anisotropy) in NVIDIA RTX. | Creating moody depth haze in exterior shots or rendering imported `.vdb` smoke, clouds, and mist in RTX Path Tracing. |
| **Camera** (`camera`) | Defines and frames USD cameras with interactive viewport gizmos and lens/clipping controls. | Setting up shot cameras, lookdev angles, and framing renders for viewport capture into AI video/image nodes. |
| **PostFX** (`postfx`) | Applies tone mapping (ACES, Hable Filmic, Heji-Hable ALU, Reinhard, Iray), color grading, and per-channel RGB controls to the viewport. | Finalizing filmic contrast, exposure, and color look directly inside the Hydra viewport. |
| **Background Plane** (`backgroundPlane`) | Links a PNG or JPEG as a flat image plane or projects it onto three connected surfaces in Parallax mode. | Placing a backdrop behind a scene with depth for small camera moves. |

For a parallax backdrop, link the image, choose **Parallax**, and merge the Background Plane branch with the scene using **Group**. Set **Ground break** to the fraction of the image height from the bottom where the ground meets the façade. Set the reference camera's vertical field of view and height, then use **Transform** to position the whole backdrop and reference camera. **Skyline depth spacing** controls how far the top of the projection recedes behind the façade. The shot camera can move independently. Leave room at the image edges when framing a camera slide.

Choose **Show transform gizmo** to move, rotate, or scale the backdrop in the viewport. In Parallax mode, choose a saved Camera view under **Align to camera**, or use **Scan scene cameras** to find USD cameras in the composed scene. Click **Align backdrop** to capture the selected perspective camera's pose and vertical field of view at the current frame. Alignment stores a fixed projection and resets the backdrop scale to one. Orthographic and off-axis USD cameras are unavailable for alignment.

Under **Projection shapes**, add a box, choose **Box** or **Card** in its table row, and open **Transform** to place it independently in backdrop-local coordinates. A card is a double-sided XY plane. Only the portions inside the reference camera's projection are generated. Transparent PNGs use their alpha channel for opacity on the backdrop and its projection shapes.

---

## 6. Character, Pose, Animation, Hair, Fur & Cloth

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Character** (`character`) | Assembles and manages character components, rigs, and related lookdev/groom assets. | Organizing a hero character's body, head, clothing, and groom into a reusable branch. |
| **Pose** (`pose`) | Maps upstream skeletons to loaded USD animation clips or poses in an inspector table, plays clips or samples fixed frames, and supports interactive viewport pose editing with real-time `livePose` delta streaming in Omniverse RTX. | Posing characters for stills, previewing animation clips, or tweaking joint rotations live in the viewport. |
| **Animation** (`animation`) | Assigns **Spin**, **Orbit**, **Linear**, **Flock**, or trusted **Python plugin** motion to USD prim paths, wildcards, and Scatter points. See [ANIMATION_NODE_IMPLEMENTATION.md](ANIMATION_NODE_IMPLEMENTATION.md). | Turntable rotations, orbiting cameras/props, flocking birds/insects on Scatter points, or custom scripted motion. |
| **Hair** (`hair`) | Simulates and grooms strand-based hair using NVIDIA Warp GPU physics and guide-based interactive grooming. | Creating and simulating dynamic character hair that responds to movement and gravity. |
| **Fur** (`fur`) | Generates procedural or existing-groom fur with barycentric surface binding, texture-driven density/length/width/clump/frizz/bend parameters, and interactive 3D-to-UV mask painting. | Adding realistic animal fur, plush fabrics, or moss to characters and props with painted baldness/length masks. |
| **Cache Sculptor** (`cache_edit`) | Provides interactive cloth physics brushing and full-garment GPU cloth simulation over upstream meshes/caches. | Fixing cloth intersections, sculpting folds, or simulating garments directly in the viewport. |

---

## 7. DCC Round Trips

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Application** (`application`) | Connects the USD graph to external DCC tools via application profiles: **Blender** (explicit handoff USD, reversible coordinate snapshots, native `.blend` creation/reopening, manual baseline vs. edited USD/OBJ/Alembic comparison, sparse **Live Adjustments**), **Substance 3D Painter 2023+** (one-click bridge, `.spp` creation, MaterialX PBR sync), **ZBrush** (`.zpr`/`.ztl` reopening, USD/OBJ/Alembic round trips with prim correspondence), and **Marvelous Designer** (30-frame `.abc` pose ramp or `.obj` avatar export, `.zprj`/`.zpac` reopening, simulated garment + PBR pull with mm → m conversion). | Sculpting corrective shapes in Blender/ZBrush, painting PBR textures in Substance Painter, or draping/simulating garments in Marvelous Designer while keeping upstream USD changes non-destructive. |

---

## 8. AI Image & Video Workflows *(Standalone Media Nodes)*

| Node | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **ComfyUI** (`comfyui`) | Links API-exported ComfyUI workflow JSONs and submits jobs to a local server or Comfy Cloud API v2 (`COMFY_API_KEY`). Supports **Prompt** overrides, **First/Last frame** inputs (including viewport camera **Capture**), MAGI-2 Partner nodes, and in-canvas preview of generated images/video/audio. | Generating concept art, stylizing 3D viewport renders via img2img/ControlNet, or running video generation workflows using live Sublayer camera frames. |
| **MAGI-2** (`magi2`) | Calls Sand.ai's API (`SAND_API_KEY`) directly for 1080p text-to-video or first/last-frame image-to-video (including viewport **Capture**), with duration, aspect ratio, audio toggle, task ID resume, and explicit **Save MP4**. | Turning a framed 3D Sublayer viewport render (or start/end keyframe pair) directly into a 1080p AI-generated video clip. |

---

## 9. Workspace Tools & Automation

| Tool / Feature | What It Can Do | Use Cases |
| :--- | :--- | :--- |
| **Procedural Editor** | Draggable, resizable node-graph window (top bar or MaterialX **Procedural** tab) with 2D/3D noise, Worley, triplanar, UDIM **Texture 2D**, **Combine/Split Vector 3**, **Current Frame**, **Project Variables**, and **Parameter Output**. Alt-drag to detach/insert nodes on wires. | Building procedural MaterialX shaders and driving Transform, Light, Scatter, or linked Sublayer project variables from frame time or shared numeric sliders. |
| **Multi-Renderer Hydra Viewport** | Renders the live stage with **OpenUSD Storm** (rasterized, shader-failure fallback), **Autodesk Aurora** (bundled open-source DX12 DXR path tracer), or optional **NVIDIA Omniverse RTX** (Real-Time & Path Tracing). Supports node preview pinning, prim isolation, and GPU cache controls. | Fast layout/blocking in Storm, unbiased path-traced lookdev in Aurora or RTX, and pinning a downstream Output while editing upstream nodes. |
| **Megascans / Fab Library** | Local central asset browser with embedded WebView2 **Fab Browser**, automatic download redirection & ZIP extraction, nested folder rescanning, and drag-and-drop onto the canvas to create Instancer/Scatter nodes with MaterialX textures. | Browsing, downloading, and dropping Quixel/Fab 3D assets directly into scenes without duplicating files per project. |
| **Local MCP Server (`sublayer-mcp`)** | Exposes Sublayer's USD domain operations over stdio JSON-RPC. | Letting AI coding agents or scripts inspect stages, build test graphs, and render headless previews automatically. |
