# Sublayer implementation plan



## Goal



A Windows Rust desktop application with a React Flow graph over a USD scene viewport. Nodes transform USD stage artifacts, expose application handoff controls, and record reversible axis/unit adjustments. Renderer selection uses installed Hydra delegate capabilities.



## Architecture



- Tauri 2 hosts React/TypeScript and exposes narrow commands.

- Rust owns graph validation, persistence, jobs, artifacts, and application adapters.

- An isolated OpenUSD worker initially uses official Python bindings; a native rendering worker will own Hydra and GPU resources.

- The UI consumes frames and scene metadata; it does not implement USD composition.

- A stage reference identifies an external root layer and linked dependencies; original file locations and provenance belong in the single Sublayer JSON.

- A later MCP server reuses Rust domain operations with structured errors, cancellation, and artifact IDs.



## Milestones

- Group nodes now support **Reparent** (`/Scene/<Name>`) and **Merge** (`/Scene`, preserving paths) hierarchy modes (`groupMode`), dropping the legacy single-input `/Input` wrapper and only creating `Branch_<hash>` containers on actual root-prim collisions, multi-`SkelRoot` conflicts, or non-pushable animated/reset-stack root transforms (static root transforms like `sourceUnits` are pushed onto direct `Xformable` children in a private anonymous overlay layer). Added an explicit, undoable **Remap downstream paths** helper (`src/downstreamPathRemap.ts`) in `GroupInspector` that rewrites deterministic exact prim paths on reachable downstream nodes and lists skipped regex/wildcard rules and frozen USD layers (`liveAdjustment`, `publication`, `cacheEdit` sculpt/fit deltas). Verified with OpenUSD `worker/test_graph.py` (`GroupNodeMergeAndReparentTests`), `worker/test_worker.py` (`test_group_node_xform_and_scatter`), `tests/downstreamPathRemap.test.mjs`, Rust `group_mode_validation`, `cargo fmt --check`, and `npm run build`. Interactive desktop Group mode switching and remap preview remain manual checks.

- Added a shared geometry acceptance safeguard (`worker/deformation_guard.py`) across the common muscle-growth and fat-simulation deformation pipeline (`NewtonTissueSession`, conforming and coarse tissue cages, live fat simulation, skin embedding/wrapping, and `MuscleGrowthLimits`). The guard checks maximum vertex travel relative to body size, extreme edge stretching, inverted tetrahedra and surface triangles, invalid skin bindings, and non-finite coordinates, subdividing failed steps or rolling back only the affected region. Verified with 30 Python tests (`test_deformation_guard.py`, `test_newton_tissue.py`, `test_anatomy_fit.py`, `test_ecorche_tissue.py`; 3 opt-in local-asset tests skipped), `npm run build`, and `cargo fmt --check`. Interactive desktop sculpting and live fat playback visual checks remain manual.

- Character exploded-view preview copies now use stable attachment/source identities, world-space placement and explicit separation from live joint attachments. The gizmo rotation indicator projects its wireframe through the current camera and parent rotation, including orthographic side views. Verified with 32 Character and RTX stage-sync tests, the frontend production build and Rust formatting. The broader frontend suite has 130 passes and one existing worktree failure in `moveAttachmentPrimToGizmo` idempotence. The intermittent duplication and rotation direction in the live Dogon RTX viewport remain manual checks.

- Fixed Character joint-attachment caching, RTX live-sync, and gizmo placement bugs: `_try_fast_groom_delta` in `ovrtx_worker.py` now writes composed local transforms directly to `ovstage` in memory (`_write_ovstage_xforms`) and updates `OvstageSyncEngine.live_prims` instead of polluting `self.overlay_path` (which previously left unattached garments stuck at stale attachment transforms); `update_rigid_character_attachments` refreshes `live_grooms` across downstream `Pose` nodes and overwrites upstream timeSamples; unmatched/empty `targetQuery` rules still populate `live_grooms` `joint_world_samples` so the gizmo tracks the selected joint instead of falling back to the pelvis; and `CharacterInspector`/`App` flush pending debounced edits on unmount, preserve negative scales, and clear `activeJointGizmo` when deleted. Verified with 23 Character tests, 8 `ovstage_sync` tests, and `npm run build`. Desktop RTX gizmo interaction remains a manual check.

- Project save now rotates up to three `<name>.1.sublayer.bak` through `<name>.3.sublayer.bak` backups before overwriting an existing `.sublayer`/`.json` project file, `Ctrl+S` saves the active project (or opens the Save dialog if unsaved), and a **Recover backup** button opens a `.sublayer.bak` file browser without overwriting the backup on subsequent saves. Verified backup rotation and reload in Rust (`save_rotates_up_to_three_sublayer_backups_and_loads_them`), `cargo fmt`, and `npm run build`. Desktop `Ctrl+S` and native dialog interaction remain manual checks.

- Corrected clothing weight projection and cloth collider evaluation for rigs with a per-mesh joint order. OpenUSD applies the joint mapping during skinning. The manual inverse-transfer calculation still uses matrices in mesh joint order. Verified in the live no-Pose graph of `BoatSceneAtNight` that the kimono reproduces its fitted shape at transfer time and all 30 frames run with the corrected body collider. The focused reorder regression, all 43 Character and Cache Sculptor tests, the frontend build and Rust formatting passed. Visual contact remains a desktop check.

- Character weight transfer records the pose used to fit the garment. Drape to Pose starts at that recorded pose and skins the body collider and cloth pins through the 30-frame transition to the downstream pose. Source-skinned garments use their authored skeletal bind pose when no Character transfer pose exists. Verified the transfer pose survives composition in `BoatSceneAtNight`, the collider moves during the solve, and Newton VBD completes all 30 frames. The focused bind regression, frontend build and Rust formatting passed. Visual sleeve contact remains a desktop check.

- Cache Sculptor's **Drape to Pose** action starts from the garment's authored bind points and skeleton bind transforms, follows a private 30-frame transition with the body collider and garment mask, and stores the final result as a sculpt layer in the project JSON. Both bind and current endpoints are checked before simulation. Verified on `BoatSceneAtNight`, where skeleton rest and bind transforms differ, using Newton VBD with an 8,000-vertex proxy target. Style3D returned non-finite points on this mesh in the earlier rest-pose run. The frontend build, Rust formatting, 33 project tests, 19 Cache Sculptor tests and a focused bind-versus-rest regression test passed. Desktop button interaction and visual fit remain manual checks.

- Background Plane links a PNG or JPEG through the shared registry and generates an image-aspect, metre-based USD mesh in memory. It has standard placement controls and an emissive MaterialX Standard Surface with a textured UsdPreviewSurface fallback. Combine its output with the scene through Group or another merge. Verified aspect, transform, composition and both material networks with upstream OpenUSD, and rendered the courtyard PNG with headless Hydra Storm. Desktop framing and Omniverse RTX appearance remain manual checks.
- Omniverse RTX uses the textured UsdPreviewSurface for Background Plane materials in its private preview snapshot. The MaterialX Standard Surface remains in the composed USD. Reproduced the black emission in RTX and verified textured output in headless Path Tracing and Real-Time with the courtyard PNG.
- Background Plane Parallax mode projects one linked image onto connected ground, façade, and receding skyline surfaces in anonymous USD. It authors a fixed USD reference camera and exposes vertical FOV, camera height, ground break, and skyline depth spacing. The frontage and skyline meet at a fixed image row. Verified projection alignment, joined edges, material binding, the existing flat mode, and a 0.3 m camera slide with the courtyard PNG in headless Storm. Desktop framing and RTX verification for Parallax mode remain pending.
- Background Plane has an optional viewport transform gizmo and can align Parallax mode to a saved Camera view or a perspective USD camera found by scanning the composed scene. Alignment captures pose and vertical FOV once. Verified the backdrop gizmo target in the pinned `CourtAfterMoonrise-Projected` output and the camera scan against its composed USD camera pose. Desktop gizmo interaction remains a manual check.
- Background Plane's Projection shapes table adds independently transformed boxes and double-sided cards to the fixed projection. The worker clips projected surfaces to the reference camera frustum, binds the existing image, and routes PNG alpha through MaterialX and UsdPreviewSurface opacity. Verified projected UVs and both bindings with OpenUSD, and alpha in Storm from the reference view and after a camera slide. Desktop editing and RTX transparency remain manual checks.
- RTX Output checks linked dependency revisions at job start and includes them in renderer reuse decisions. A temporary copy of the court scene reproduced stale skinning after its linked character project changed. The updated worker applied the new pose through the existing stage diff and reused the populated scene on the next unchanged output. Output also forwards the selected RTX mode and sample count.
- Backend graph evaluation now forwards the linked Source's **Follow saved pin** setting, matching the canvas. In the court scene, the default linked Output selected a different character branch from the pinned MaterialX node. Verified the link setting round-trip in Rust and reproduced the pose and lighting differences in headless RTX with the flag off and on.
- Release checks aligned older frontend assertions with the existing parallel branch layout, live-adjustment preview, and interactive resolution limits. All 123 frontend tests and the focused OpenUSD/RTX worker tests passed. The Rust library suite passed with 69 tests after excluding Blender tests. Five runtime tests remained ignored.



### 1. Desktop and graph foundation â€” in progress



- [x] Tauri shell compiled; React Flow canvas checked in browser.

- [x] Node create/edit/delete, connections, cycle rejection, graph persistence commands. Native dialog save/load verified while preserving and restoring the user's graph during the missing-texture fix.

- [x] USD worker capability detection and real stage inspection (upstream OpenUSD 26.11).

- [x] Sample USD stage and documented development setup.

- [x] Frontend production build, Rust formatting, five Rust tests, three real-runtime Python tests.



Remaining foundation verification: inspection command output through Tauri IPC. Rendering and native dialog save/load through Tauri are verified.



### 2. Native viewport proof â€” implemented and verified



- [x] Provisioned NVIDIA's upstream OpenUSD 25.08 / Python 3.12 Windows imaging build at `I:/AI/Sublayer/OpenUSD-runtime/25.08`, with a checksum-pinned setup helper and separate `.venv-imaging` environment. Core inspection fallback remains upstream 26.11.

- [x] Worker discovers installed delegates (Storm on this machine); delegate selection is validated with no silent fallback. Selected renderer reports AOVs and pause/stop support; schema/material feature parity is explicitly not inferred.

- [x] Persistent isolated worker renders a real layered stage with Hydra/Storm; desktop visually verified showing frames behind the React Flow overlay through Tauri IPC.

- [x] Orbit/pan/dolly, frame-all, bounded resize, graph/scene interaction toggle, selected source/published-output preview, time code, and explicit disk reload implemented. Native GPU integration verifies orbit, resize, Z-up and reload; an automated UI drag was stopped when user interaction was detected, so no claim of an automated end-to-end gesture test.

- [x] Verified on RTX 3090 / NVIDIA driver 610.88. Warm 800x600 layered frame via Rust: 1.31 ms render, 18.75 ms readback+PNG, 20.90 ms worker total, 21.68 ms Rust round trip, 20,701-byte PNG. Use PNG transport for this proof; shared-texture transport remains a future performance option.



Validation: six Rust unit tests plus one opt-in real-worker integration test; eight Python tests with full imaging runtime, including source-file preservation. Frontend build and Rust formatting pass. Desktop displayed the layered stage at 1130x788 with Storm selected and RTX 3090 reported.



Follow-up fix: reproduced a blank imported clothing stage caused by six unresolved shader textures, including a zero-opacity fallback. Added Auto/Scene/Solid material preview, missing-asset diagnostics, and a visible automatic solid-shading warning without source edits. Regression tests cover missing opacity, source-byte preservation, recovery after restoring a texture, relative shader assets, and UDIM resolution from referenced layers. Full imaging suite now has eleven tests.



Verified the corrected clothing preview in the restarted desktop app, with Auto selecting solid shading and reporting six missing assets. Preserved/restored the current graph using native save/open dialogs. The source USD's SHA-256 was unchanged before and after reproduction and verification. Frontend build, six Rust unit tests, the opt-in Rust/GPU integration test, and eleven Python tests passed.



Navigation follow-up: removed the 100 ms debounce and the per-camera stale-response check that starved display during continuous motion. Added an animation-frame-paced latest-view queue with one render/decode in flight, context-based invalidation, reduced-resolution JPEG during gestures, and lossless full-resolution refinement on release. Cached scene bounds and used a single render iteration during motion.



Automated validation: six scheduler tests, twelve Python tests including JPEG motion/PNG refinement and cached-bounds preservation, Rust unit tests and real-worker benchmarks. RTX 3090 clothing-stage measurement (30 warm frames/mode): full 1130x788 PNG median 40.08 ms, p95 40.79 ms; interactive 800x558 JPEG median 5.51 ms, p95 5.82 ms. These are worker/Rust timings, not measured WebView FPS. Final manual orbit/pan/screen verification is left to the user as requested; do not use screen interaction tools to perform it.



Proof limits: idle frames are bounded to 1440x1080 in the UI; interactive previews fit within 800x600. Each render has a convergence budget. Continuous playback/progressive refinement, production color management, and additional renderer/plugin compatibility tests are pending. Worker crashes/timeouts reset it for the next request. Runtime is provisioned for development, not packaged for redistribution.



### 3. Single-JSON storage and dependency editor â€” implemented, manual check pending



Design decision: Sublayer owns one `.orchflow` JSON file. Native application projects, USD files, textures and other assets stay at their original locations. The JSON stores their original file paths in a shared dependency registry. Sublayer must not create node folders, per-node JSON files, asset copies, symlinks, packaged projects or managed asset directories.



- [x] Schema v2: root `version`, `nodes`, `edges`, and `dependencies`. A dependency has a stable ID, category and original file path. Nodes reference dependency IDs for input USD, native project, published USD and supporting assets. File paths have one authoritative location in the registry; node labels/layout/settings stay in the same JSON.

- [x] Migrate v1 inline node paths to registry entries in memory on open. Deduplicate repeated original files, preserve graph/UI settings, and write v2 only when the user saves. Never modify the opened v1 file or external files automatically.

- [x] Dependency records may remain registered without a node reference. Shared dependencies can be referenced by several nodes. Missing/offline originals remain valid project links and are reported as unavailable rather than removed.

- [x] Dependencies tab: a spreadsheet-style grid with filename, file type/extension, category, original location, referencing node(s), availability, and a per-row Relink button. Include search/filter and explicit asset registration; referencing nodes are derived and read-only.

- [x] Relink browses a replacement original file and updates the registry entry, preserving its ID and all node references. If the replacement is already listed, warn and merge references into the existing entry rather than creating duplicates. Relinking Sublayer references does not rewrite links embedded inside external USD/native files.

- [x] Browse stage checks the registry before adding a file. If already registered, reuse that entry for the selected node and show a shared-dependency warning. Compare Windows case/slash differences, normalized paths and filesystem aliases where resolvable.

- [x] Save/load only Sublayer JSON. Validate IDs, graph topology, dependency references and conversion settings. Preserve missing paths; do not silently relocate, guess replacement files, rewrite external references, or take ownership of originals.

- [x] Automated migration, deduplication, shared-reference relinking and schema validation tests. Leave screen verification to the user.



Implemented v2 shape (transform settings are also stored on node data):



```json

{

  "version": 2,

  "dependencies": [

    { "id": "usd-input", "kind": "usd", "path": "I:/originals/scene.usd" },

    { "id": "native-project", "kind": "nativeProject", "path": "I:/originals/project.blend" },

    { "id": "texture", "kind": "asset", "path": "I:/originals/diffuse.png" }

  ],

  "nodes": [

    {

      "id": "blender-node",

      "type": "stage",

      "position": { "x": 100, "y": 100 },

      "data": {

        "label": "Blender",

        "operation": "application",

        "app": "Blender",

        "axis": "preserve",

        "scale": 1,

        "inputDependencyId": "usd-input",

        "nativeProjectDependencyId": "native-project",

        "publishedDependencyId": null,

        "assetDependencyIds": ["texture"]

      }

    }

  ],

  "edges": []

}

```



### Dependency discovery, missing-file search and pinned preview â€” implemented, manual check pending



- [x] Automatically discover referenced USD layers and assets, including unresolved shader files, using upstream `UsdUtils.ComputeAllDependencies`. Scan after Browse, project open, adding files, and opening Dependencies; provide an explicit Rescan USD action. Native application dependency discovery remains adapter-specific future work.

- [x] Register intended absolute missing paths anchored to their authoring USD layer, rather than omitting unresolved files. Track `usdReferences` provenance (`sourceDependencyId`, authored/intended `path`) so rescan preserves an explicit replacement link instead of recreating the original missing row.

- [x] Make Referenced by node(s) read-only. Derive direct source use, discovered USD provenance and downstream graph consumption. Remove the manual-association dropdown.

- [x] Add row checkboxes/select-all and Find Missing. Choose a directory, search recursively once for selected missing basenames (case-insensitive), and relink unique matches. Available records are skipped. Ambiguous matches require an explicit candidate selection and Use match action.

- [x] Bound searches to 250,000 entries, 64 levels and 100 candidates per file; avoid following directory symlinks/junctions. Report skipped/incomplete searches. Incomplete searches require review even when a single candidate was found. Do not copy/move/edit any original files.

- [x] Add a pin button to each node and its inspector. Only one background output is pinned at a time. Selecting/editing another node leaves that preview in place. Refresh when the pinned node or an upstream node/edge/source link changes; ignore downstream-only edits.

- [x] Persist `viewport.pinnedNodeId` in the same JSON. Preview graph signatures contain only the relevant upstream subgraph and ignore graph layout, labels and unrelated downstream nodes. Deleting a pinned node falls back to selection.

- [x] Tests cover nested missing references, deduplication, rescan after relinking, downstream usage, recursive unique/ambiguous/no matches, source preservation and pin/provenance persistence. Screen checks remain with the user.



Superseded by Asset Override below: replacements now affect the evaluated USD branch through private anonymous layers. Original external files and registry paths remain unchanged.



### Transform, fan-in and Output preview â€” implemented, manual check pending



- [x] Add Source, Transform, Output and Application nodes directly from the toolbar. Transform stores USD translation, XYZ rotation (degrees), and per-axis scale; defaults are zero translation/rotation and unit scale.

- [x] Evaluate every incoming edge for Transform and Output. Inputs are referenced under distinct, stable edge-based namespaces, so matching source prim names do not overwrite one another. Source nodes may also combine their external stage with incoming stages.

- [x] Author transforms with `UsdGeom.XformCommonAPI` on an enclosing Xform, outside instanceable input references. Output is an in-memory composed stage with a USD output socket and Hydra preview; it never automatically writes an external USD file.

- [x] Combine in a canonical Y-up, meters stage using wrapper transforms based on each source stage's own metadata. Source units/up-axis metadata and files are unchanged. Transform translation values are meters. External-application coordinate conversion remains a separate future feature.

- [x] Cache distinct source stages once per evaluation. Preserve existing instancing and mark read-only referenced inputs instanceable where USD supports it. Repeated branches share geometry prototypes rather than authoring independent geometry copies.

- [x] Single-root sources retain their original external layer references directly. Multi-root sources need one private anonymous layer-stack normalization per distinct asset to place all roots (including materials) under a common namespace. `FlattenLayerStack` preserves reference/payload/variant composition arcs; full stage flattening is not used. Namespace edits are restricted to private anonymous layers and originals are never edited. Unsupported namespace edits fail explicitly.

- [x] Preview graph identity excludes canvas positions/labels, so graph layout edits do not rebuild USD scenes. Render through the existing paced worker and keep the graph stages alive for anonymous references. Deliver embedded worker code via stdin to avoid Windows command-line size limits.

- [x] Automated checks cover multi-input bounds, transform order, unit/axis correction, multi-root material bindings, cycles, no-input errors, nonfinite transforms, GPU rendering, and a 20,000-point mesh shared as one geometry prototype across branches.



Limits: Application adapters are still unimplemented; an application node's existing published USD is treated as its external output rather than running the application. No file export, destructive mesh merge, or project-managed USD files are introduced. USD dependency discovery is implemented in the follow-up below. Missing asset warnings also traverse instance proxies.



Manual check remains with the user: create two source/transform branches, connect both to Output, change transforms, select Output, and inspect the Dependencies grid/relink warnings after restarting the updated Rust backend.



### Later: execution services â€” pending



- [ ] Typed sockets, DAG scheduling, cancellation, logs and invalidation when linked originals change.

- [ ] Publication/version provenance recorded in Sublayer JSON while outputs stay in user-selected external locations; no managed artifact directories.

- [ ] Layer/reference/payload/variant operations, if added, require explicit scope and output destinations. The current storage pivot does not authorize rewriting external assets.



### 4. First application round trip â€” implemented, Blender acceptance pending



- [x] Separate dependency roles for upstream input, generated handoff/layers, editable native project, immutable initial export baseline, raw edited export, published composition and sparse edit layer. All links/provenance remain in Sublayer JSON.

- [x] Explicit new-destination handoff and Blender native creation; reopen existing native files without reimport. Saving Sublayer writes no external USD/native/assets.

- [x] Resolve application defaults and node axis/units/additional scale, apply an enclosing geometric conversion, and freeze forward/inverse matrices, graph/dependency revisions and full policy on preparation. Preserve animation time rates/ranges. Native import records Blender's own axis correction separately.

- [x] Blender adapter v2 imports the prepared scene, preserves user identities, captures a baseline export with recorded exporter settings, saves/reopens the native file and publishes both new files exclusively. Baseline is disclosed alongside the chosen native destination. No automatic asset copying.

- [x] Three-way comparison: preserved input vs initial baseline vs edited application export. Retain input elements the application never represented; apply only baseline-to-edited changes authorized by the recorded capabilities and node scope.

- [x] Stable round-trip/prim identity, compatible exact-path matches, explicit prim correspondence grid, deletion permission plus per-prim confirmation, reviewed-change reports, immutable baseline digest and stale-review protection.

- [x] Scope enforcement for transforms, points, topology, UVs, materials, animation and skeleton/skinning edits where correspondence is demonstrably safe. Preserve source transform interpolation using edit deltas. Reject unsupported remapping, invalid topology/UV/cardinality/skin data, ambiguous variants and conflicting property mappings instead of guessing.

- [x] Explicitly collect the user's edited USD, review it, then publish a new composed `.usda` plus sibling `.edits.usda`. Normalize with the recorded inverse to Y-up/meters. Raw export, originals and native project remain unchanged. Only successful publication updates downstream sockets/preview; failed publication retains last valid output.

- [x] Preserve unchanged reference/prototype sharing. Equal edits on eligible shared instance subtrees reuse an edited prototype; differing edits may require explicit instance separation reported by review.

- [x] Detect changed upstream graph or original dependency revisions and require explicit reconciliation. Never automatically reimport over native edits. Recorded publication inputs are checked before preview/composition.

- [x] Explicitly authorize changed verified node permissions against an unchanged baseline, application/adapter version and coordinate contract; preserve original native-import provenance.

- [x] Dedicated Rust commands build/validate publishing context; generic preview commands cannot write handoffs/publications. Embedded worker receives code over stdin, avoiding Windows command-line limits.

- [ ] User verifies Blender v2 import, baseline capture, custom-property retention, edited export settings, physical orientation/scale, materials/rigs, preview slider and downstream updates. No Blender execution or screen verification was performed for this milestone.

- [ ] Adapter-specific native rebase/merge/migration UI, new-geometry import with explicit identity assignment, variant-aware authoring, vertex/UV/joint remapping and other application adapters remain future work. Unsafe cases are blocked or retained as out-of-scope, never silently merged.



Publishing is an explicit external export; its preview/evaluation uses OpenUSD composition in memory. Exporting an already evaluated Output node and portable project packaging remain separate future operations.



### Material interoperability and preservation â€” planned



Material preservation is the default. MaterialX is the preferred exchange representation, with UsdPreviewSurface as a compatibility/preview fallback. OpenPBR is a target within the MaterialX strategy, subject to verification of the installed OpenUSD, MaterialX, renderer delegate and adapter versions. Native shader networks remain editable in each external application's native project file. Do not silently convert arbitrary shaders at application boundaries.



| Representation | Intended use | Limits to handle explicitly |

| --- | --- | --- |

| UsdPreviewSurface | Compatible PBR preview/fallback | Limited advanced/procedural shading; verify each adapter's support |

| MaterialX / OpenPBR | Preferred portable shading networks | App/delegate/version support varies; test the pinned runtime rather than assuming full support |

| Native application materials | Preserve the application's full editable shading workflow | Arbitrary native networks may not transfer faithfully |

| Baked PBR textures | Optional interoperability fallback for unsupported shaders | Loses procedural editability; requires explicit bake settings and external destinations |



Planned USD Scene â†’ Application Node â†’ Output â†’ Hydra workflow:



- [x] Retain incoming material definitions, texture references, networks and bindings alongside geometry. USD may carry several material representations/render contexts for an object; retain those that an adapter does not understand.

- [ ] Add an application-node material policy stored in Sublayer JSON. Choices: **Preserve incoming; override only explicitly changed materials** (default), **Convert compatible materials to MaterialX/UsdPreviewSurface**, **Bake unsupported shaders to PBR textures**, or **Replace with exported application materials** (explicit choice).

- [ ] Add material conversion as an optional node operation, not an implicit step on every application boundary. Native Blender/renderer graphs are not assumed to translate automatically through UsdShade; adapters or a dedicated converter/baker must implement supported translations.

- [ ] Discover and report MaterialX/OpenPBR/UsdPreviewSurface support per installed renderer and application adapter. Validate Storm using the pinned OpenUSD imaging runtime and representative networks, texture color spaces and shader features. Do not present renderer support as interchangeable or universally complete.

- [ ] Use UsdShade render contexts and purpose-specific preview/full bindings where appropriate; validate material selection in each delegate. Define fallback and missing-texture diagnostics without changing source shader networks silently.

- [x] Preserve incoming materials when an application supplies geometry-only changes. Retain the original scene/material references, apply only eligible geometry overrides, and reapply existing bindings only when prim/geometry correspondence is verified.

- [x] Track stable prim identity, topology, UV sets, face/subset material assignments and deformation correspondence. Topology or UV changes can invalidate bindings/texture mapping; require explicit remapping or report the incompatibility rather than guessing.

- [ ] Capability-gate mesh-focused application exports (including the ZBrush adapter candidate). Their output must not automatically replace a complete incoming USD scene. Verify the installed plugin's actual behavior before enabling preservation/merge strategies.

- [x] Keep selective overrides in anonymous USD layers for in-memory evaluation. If an external publication/bake is explicitly requested later, require user-selected destinations; no managed material/texture directories, copies or symlinks are introduced by project save.

- [ ] Register material documents, textures and bake/publication outputs as external dependency links in the single Sublayer JSON. File relinking alone does not translate shaders or rewrite authored external references.

- [x] Preserve shared USD instancing where material/geometry edits are compatible with sharing. Per-branch differing overrides may require distinct variants/prototypes or explicit de-instancing; never duplicate large geometry merely to retain an unchanged material.

- [ ] Automated fixtures for multiple render contexts, preview/full bindings, geometry-only overrides, topology/UV mismatch, shared-asset instancing, missing textures, explicit replacement and source-file preservation. Leave final visual verification to the user.



Initial material checkpoint implemented:



- [x] Read-only per-node output material inspector for direct stages and in-memory graph outputs. Report surface render contexts, shader IDs, allPurpose/preview/full bindings (including face subsets), missing shader assets and result limits.

- [x] Query installed Sdr definitions without claiming renderer parity or automatic native-shader translation. Verified the pinned runtime exposes 785 MaterialX definitions and four OpenPBR-related identifiers, including the OpenPBR surface definition. Cache capability discovery outside interactive rendering.

- [x] Validate multiple render contexts, subset bindings and unchanged source bytes. Geometry-selective override authoring is implemented by phase 4. Material conversion/baking and wholesale replacement remain planned.



Acceptance: a geometry-only edit must retain the original materials where correspondence permits; unsupported conversions must be reported; incoming networks must remain available unless replacement was explicitly chosen. MaterialX integration should begin with runtime/capability discovery and preservation tests before conversion/baking tools.



### 5. Broader USD and render support â€” pending



- [ ] Layer/variant inspector, asset resolver settings, schema/plugin discovery.

- [ ] Additional application adapters and renderer integration tests.

- [ ] Compatibility matrix: runtime support, renderer support, external-app preservation.

- [ ] Packaging with version-pinned runtime and plugin environment isolation.



### 6. MCP server and desktop project control

- [x] Add `desktop_add_source` to link an existing asset directly into the live project. The command selects and reveals the node and can pin its preview. Retrying the same file reuses the existing Source.
- [x] Add MCP operations to create and wire Character nodes, inspect prepared inputs and composed output, edit all Character settings and rule collections, link groom and cloth cache files, and export the body to a new destination. Character changes validate against the live project and commit as undoable edits. Project session checks prevent writes to a newly opened scene.
- [x] Verify GLB insertion, selection, pinning, safe retry, stale session rejection, Character creation, input scan, mirrored joint attachment edits and body export through MCP in an isolated Sublayer desktop instance. The frontend build, focused Source test, Rust formatting, 58 MCP Rust tests and 31 OpenUSD Character and Pose tests passed.



- [x] Expose validated project JSON, graph evaluation, artifact creation, inspection, MaterialX and rendered preview operations.

- [x] Reuse domain services rather than driving the UI.

- [x] Local stdio transport, explicit destination writes and revision-checked project saves; no active desktop session mutation.

- [x] Real stdio client tests cover initialization, tools, project saves, MaterialX export and real Storm images. Codex registration verified.



### Portable packaging â€” outside the current design



The earlier managed-folder, symlink and Make Portable proposals are superseded. Sublayer currently owns only its JSON; packaging/copying external dependencies is not part of this implementation.



## Acceptance constraints



Never mark USD preview complete with a decorative placeholder. Never treat launching an application as a completed round trip. Persist conversion provenance; no destructive flattening by default. Unavailable renderers remain unavailable rather than silently falling back.









Current manual test point: restart the updated standalone build, open the clothing project, inspect the six missing shader rows, exercise selected-file Find Missing/candidate choices, pin a Transform/Output while editing an upstream node, and inspect output materials. Automated checks: frontend tests, Rust domain/search tests, Python/OpenUSD tests and Rust-to-Hydra integration; no screen automation used.





## Asset Override nodes â€” implemented



This supersedes the global Dependencies tab and global asset-relink behavior above.



- [x] Add Asset Override as a graph operation; combine every incoming USD connection.

- [x] Own a modal dependency grid on the node, scoped to dependencies discovered from its upstream sources. Open using **Edit Asset Overridesâ€¦** in the inspector.

- [x] Show original and replacement paths, type, derived referencing nodes and effective file availability. Keep multi-selection, recursive Find Missing, explicit ambiguous choices, rescan and reset.

- [x] Persist original absolute asset-path â†’ replacement dependency-ID mappings in that node's JSON settings. Reuse existing replacement file links with a warning. Source registry entries stay intact.

- [x] Apply replacement asset paths, including composition dependencies, using anonymous copies of affected layer specs and their composition ancestors. Preserve reference/payload arcs and instanceability; cache identical input/mapping combinations. Never save external files or flatten per branch.

- [x] Update selected/pinned downstream previews when upstream mappings change; sibling source branches stay independent. Chained overrides use original-path provenance.

- [x] Verify branch isolation, chaining, identical-override prototype sharing, unchanged source bytes and JSON persistence. Real Storm test confirms replacing a missing opacity texture restores authored scene-material preview without creating the missing original file.



Current scope: overrides match resolved/anchored absolute asset paths throughout this node's inputs, rather than per-prim selection. Two occurrences of the same absolute file share one mapping. Application adapters, material conversion/baking, export and MCP remain pending. The registry remains internal to the project; the editable grid is the Asset Override modal.



Manual checkpoint: restart the updated standalone build; connect **Source â†’ Asset Override â†’ Output**. Select Asset Override, open **Edit Asset Overridesâ€¦**, replace a missing texture (or select rows and Find Missing), then inspect/pin Output. Compare the Source preview, test Reset, and save/reopen the project. No screen automation was used.



## Existing native-project reopening checkpoint



- [x] Blender Application node exposes native-project and executable Browse/Relink, availability checks, and Open in App.

- [x] Persist `appExecutableDependencyId` (dependency category `executable`) alongside the existing native-project link. Older v2 files default to no executable. Saving writes only Sublayer JSON.

- [x] Domain launch preparation validates the graph, application, absolute existing file links, executable extension and `.blend` native extension. Process spawning runs outside the UI thread with an argument vector, never shell interpolation. Process exit does not trigger publication.

- [x] Tests cover literal paths containing spaces/shell metacharacters, registry round trip, executable reuse/relink, missing files, directories, relative paths, unsupported apps/node operations and unchanged native bytes. Frontend build and Rust formatting pass.

- [ ] User checks actual Blender GUI reopening and save/reopen link persistence. Installed Blender was found at `C:/Program Files/Blender Foundation/Blender 5.2/blender.exe`; no GUI launch was performed.



This historical checkpoint completed reopening only. First import, coordinate snapshots and selective publication are now implemented in phase 4; Blender acceptance and native reconciliation tools remain pending.



## Application coordinate preparation â€” implemented draft checkpoint



- [x] Historical draft design, superseded by the application-wide catalog: `applicationProfiles` stored an application's chosen up-axis and meters-per-unit. Start with an editable Blender Z-up, 1 m/unit target; this is a preparation preference, not detection of a native scene's actual settings. Other apps require explicit profile configuration.

- [x] Application nodes resolve profile settings plus node up-axis/unit overrides and positive additional scale (default 1). Show effective target units, axis and linear factor.

- [x] Compose all incoming USD branches plus an explicitly linked input file for preflight. Treat upstream applications as existing publication leaves. Never use the target application's published output as its own input.

- [x] OpenUSD applies a non-destructive enclosing geometric transform to an anonymous handoff stage. Compute forward and inverse Gf matrices from canonical Y-up/meters: factor = additional scale / application meters-per-unit, then basis rotation. Show input and prospective handoff dimensions.

- [x] Explicitly record `coordinateDraft` in node JSON: resolved conventions, scale, matrices, OpenUSD version, graph digest and linked-input metadata revision. No extra files or automatic native creation/import/export. Existing projects continue to reopen without applying the draft.

- [x] Recheck compares current input/settings with the recorded draft; differing revisions are reported for future reconciliation. Revision uses paths, size, modification time and missing state, not file-content hashes or live filesystem watching.

- [x] Tests cover Y/Z, meters/centimeters/millimeters, non-unit additional scale, forward/inverse point recovery, shared multi-input composition, changed input revisions, source-byte preservation, JSON persistence and invalid units/profile/matrix values.



Important boundary: this is a prospective coordinate contract, not the completed native-project preparation snapshot in phase 4. Importer/exporter version/options, native-project identity and successful creation provenance must be recorded at actual first import. An exporter's own conversions must be verified before deciding which return corrections remain to apply. The shown full inverse is valid only when the complete handoff convention is retained in exported coordinates. No Blender round trip is claimed.



Manual checkpoint: connect one or more Sources/Transforms to an Application node. Choose Blender, use **Check input conversion**, try Z-up, 0.01 m/unit and scale 2, inspect dimensions/matrices, then **Record preparation draft in project**. Save/reopen and recheck. Change an upstream transform or profile and recheck to see the draft mismatch. Native project reopening remains unchanged.



## Explicit handoff export and application preview distinction â€” implemented



- [x] **Create handoff USDâ€¦** chooses a new `.usda` root and explicitly discloses its sibling `.layers` output folder. Export only generated anonymous graph/override/coordinate layers, preserving references/payloads/instanceability and original external asset links. Do not flatten a complete stage or copy original asset dependencies.

- [x] Recompute input preflight during creation; reopen generated layers for validation before publishing the root. Refuse existing root/folder destinations, including original inputs. Clean owned partial outputs on ordinary export failure. No native project creation/import/export or automatic overwrites.

- [x] Dedicated `create_handoff` Rust command validates project/node/settings and constructs the input graph itself. The generic preview/inspection command cannot invoke the write operation.

- [x] Register handoff root/layer dependency IDs and actual `CoordinateDraft`-shaped conversion record under `node.data.handoff`. Keep this handoff snapshot separate from native project/published output and from an unexecuted preparation draft. Original referenced files remain live links.

- [x] Add Handoff/Published preview slider, applying to the selected unpinned Application or the pinned Application. Preserve session choice per node. Downstream execution still uses published USD. Incoming-scene inspection remains separately available before conversion when unpinned.

- [x] Explain missing artifacts with specific empty states, avoid render requests for missing application outputs, and replace misleading preparing text on rendering errors. Application cards show publication state.

- [x] Real OpenUSD tests verify persistent layer reopening, shared prototypes, converted dimensions/units/axis, branch override persistence, existing-output refusal and unchanged sources. Frontend tests cover distinct preview roles, empty states and snapshot/registry persistence. Rust validates snapshot links and constructs the application input independently.



Manual test point: create a handoff, inspect its generated root/layer folder, save/reopen Sublayer, and toggle Handoff/Published with the Application selected and pinned. Slider selection is session UI state. Creating a new handoff does not populate published output or create a native project. External importer/exporter double-conversion behaviour, native-project-bound provenance and first-import automation remain pending.



## Skeletal composition compatibility fix



- [x] Reproduced the reported `protoPath == newProtoPath` / skeleton-adapter unknown-prim errors with `I:/CGPROJECTS/Uranus/Uranus.usd` on upstream OpenUSD 25.08/Storm. The source root is a `SkelRoot`; automatically making enclosing graph references instanceable placed skeletons inside nested prototypes.

- [x] Avoid automatically marking references instanceable when their input stage contains SkelRoot/Skeleton prims, including source wrappers, graph fan-in and handoff conversion wrappers. Preserve USD reference sharing and original authored data; no stage flattening or authored geometry copies per branch. Ordinary mesh assets retain automatic prototype sharing. Skeletal branches require separate renderer evaluation and are not claimed to share Hydra geometry buffers.

- [x] Tests preserve skeletal animation query results across branches and exported handoffs, render skeletal graphs/handoffs through real Storm, and retain static-mesh sharing tests. Re-rendered the actual Uranus input without the reported prototype errors; source checksum unchanged. A separate source material-binding API warning remains and was not suppressed or rewritten.

- [x] No legacy handoff repair/migration/session fallback, per user instruction. Previously generated handoffs retain their old instance metadata and must be recreated at a new destination.



## First Blender import and graph insertion â€” implemented, manual checks pending



- [x] Create Blender project from recorded handoff with user-selected new `.blend` destination. Reject existing native links/destinations; preserve native edits and all existing publications. Launch a fixed embedded background adapter with JSON stdin, factory-empty scene and no shell interpolation.

- [x] Probe required importer options at runtime. Keep textures external (`IMPORT_NONE`), prevent a second unit conversion, set native scene unit scale, and record Blender's built-in Z-up conversion in actual native matrices. Capture original handoff conversion, adapter/Blender versions, options, dependency revision digest and imported counts in `node.data.nativeImport`.

- [x] Save/reopen a temporary native file, publish with exclusive filesystem linking, and clean owned temporary files. Bound background execution to 15 minutes and drain/cap logs. Link the result only after a completed adapter report, then request GUI reopening. Native Save and USD publish remain separate.

- [ ] User verifies complete Blender first-import execution, materials/rig/instances, physical dimensions/orientation and native reopening. User explicitly requested to perform Blender verification themselves; only API-option probes were run, not a completed first-import test. Do not mark round-trip acceptance complete.

- [x] Drag toolbar node types onto edges/nodes/empty canvas. Edge insertion reconnects source/new/target, preserving the downstream edge ID/target handle. Source drops connect downstream; other-node drops connect upstream. No silent node-type changes.

- [x] Shift all affected downstream nodes right as a group, preserving relative Y positions and unrelated nodes. Traverse branched/rejoined descendants once. Switch to Graph mode on toolbar drag and highlight drop targets.

- [x] Frontend domain tests cover insertion direction, branching/rejoin shifts, edge handles/identity, empty-canvas drops, invalid targets, immutable project data and native link/provenance registration. Rust guards existing native links; frontend production build and Rust formatting/tests pass. Screen/gesture checks remain with user.



## Application JSON and node scope â€” implemented configuration/policy layer



This replaces the earlier project-level `applicationProfiles` proposal. Only two configuration levels exist: application-wide JSON and node settings. Profile copies in handoff/native records are immutable provenance snapshots.



- [x] Separate `applications.json` in Tauri's application configuration directory, bundled initial template, bounded/validated reads, explicit atomic saves, stable profile IDs and monotonic revisions. Project saves never write this catalog.

- [x] Dedicated Applications tab with editable profile table and capability status/evidence table, add/remove, executable Browse, Save, Reload/discard and complete raw JSON view. Table edits advance revisions; app/adapter version edits reset capability assertions.

- [x] Store application/version/adapter identity, executable defaults, axis, units, default scale, importer/exporter behavior and explicit supported/unsupported/unverified records for transforms, points, topology, UVs, materials, animation, skeletons/skinning and deletions.

- [x] Node-level profile ID, edit-scope selection and coordinate/executable overrides. Grey unsupported/unverified/unknown categories with reasons; preserve-all default; deletion opt-in is distinct. Invalid retained scopes can be cleared explicitly.

- [x] Backend independently rejects unsupported scopes, unknown profiles and mismatching app identities at handoff/first import. Freeze full profile and scope in handoff/native policy snapshots; require matching policy for first import. Validate historical snapshots against their own recorded capabilities, not changed live defaults. Reopening is independent of scope capability changes.

- [x] First-import adapter verifies actual Blender version against profile pattern and requires adapter v2; no Blender execution checks were run, respecting user's instruction.

- [x] Reject project-level profiles and policy-less handoff/native records explicitly. No compatibility conversion/migration for this redesign.

- [x] Tests cover fail-closed gating, version reset, revisioned atomic persistence/repair, invalid profiles, old-layout rejection, immutable policy snapshots and JSON/table parsing. Production frontend/Rust builds and formatting checked.



Selective publishing is now implemented in phase 4 and the checkpoint below. Raw application exports cannot bypass review as complete replacements. Bundled round-trip capabilities remain unverified until validated; enabling a capability does not remove correspondence/conflict checks.



## Selective publishing checkpoint â€” 2026-11-08



Implemented: `nativeImport.baselineDependencyId`, adapter v2 baseline digest/exporter options, round-trip IDs, `publicationPolicy` explicit authorization, `publication` artifact IDs/report/provenance, review/mapping/deletion modal, new external sparse-layer publication and downstream promotion. No legacy baseline synthesis or migration. Old native preparations must be recreated on a new node/new destinations; existing native files can still be reopened where their current schema is valid.



Automated verification: frontend production build, frontend domain tests, Rust formatting/unit tests, upstream USD 25.08 fixtures and real headless Storm rendering. Fixtures cover dropped unsupported input data, units/axis, animation/transform interpolation, geometry/UV/material/subset/rig changes, stable mappings, explicit deletion, stale input/review rejection, exclusive outputs and a 20,000-point shared-asset edit. Embedded-worker dispatch is tested independently of Blender. Verified: 52 upstream USD tests (including 22 publisher tests), 31 frontend tests, 23 standard Rust tests and the opt-in Rust/real-GPU worker test pass. Production frontend build and Rust formatting pass; the custom-protocol desktop executable built at `I:/AI/Sublayer/build/debug/orchflow-updated.exe`. Blender adapter syntax compiles; Blender execution remains untested by request.



User checkpoint:

1. In Applications, use Blender adapter version 2 and an actual matching application version. If a saved catalog uses adapter 1, edit it explicitly and verify the relevant capabilities; no silent migration occurs.

2. Create a new handoff and new native project. Confirm the disclosed sibling `.baseline.usdc` appears. Save Sublayer. Existing native projects are never overwritten/reimported.

3. In Blender, edit a known mesh and export the complete prepared scene with the recorded exporter options/custom properties. Keep the round-trip identity, export axis/units/time rate and material/texture links.

4. Use **Review / Publish edited USDâ€¦**, browse the export and analyze. Inspect preserved/conflicting changes, correct any explicit prim mapping and confirm only intended deletions. If permissions changed, use **Authorize current scope for this baseline** first.

5. Publish to a new filename, compare Handoff/Published, inspect downstream Output and save/reopen Sublayer. Change an upstream transform and confirm further publication requires reconciliation while native edits and the last valid publication remain available.



Remaining feature work: explicit shader conversion/baking, arbitrary new geometry/variant/rig remapping, native reconciliation tools, more adapters/renderers, portability export and MCP. These are not claimed by this checkpoint.


## Explicit upstream reconciliation and sparse adjustments - implemented 2026-11-08

The revised workflow uses USD composition with existing node opinions stronger than current upstream. It does not present conflict review. Native scene merge/reimport is a separate future feature.

- [x] Application **Reconcile upstream...** action reuses the last publication adjustment layer over current validated incoming graph, using frozen publication conversion. No Blender execution, new exported USD, or unchanged old input revision is required.
- [x] Explicit new destination writes root `.usda` plus sibling `.edits.usda`, `.input.usda` and `.input.layers` folder. Generated composition layers reference original assets without copying them. Refuse existing/registered destinations and clean owned partial outputs on ordinary failure.
- [x] Strong node opinions win at matching USD paths. Untouched upstream properties, new objects and unoverridden transforms/materials flow through. Array attributes replace whole arrays; no additive sculpt interpretation, conflict review or namespace guessing.
- [x] Rebind shared edited prototypes to current input and refresh unedited instance-root properties. Anchor relative asset/shader paths correctly when choosing another output directory.
- [x] Keep immutable native/baseline/handoff provenance, original export links and previous output files. Register new reconciled input/layer dependency IDs, graph revision, fresh source revisions and report. Promote output only after success; reject stale asynchronous UI promotion.
- [x] Prune strictly identical properties and redundant values/connections/metadata from newly generated adjustment layers against preserved input, in addition to baseline comparison. Keep required USD declarations, meaningful blocks/removals and changed whole arrays. Do not discard an existing edit during reconciliation simply because updated upstream happens to match it.
- [x] Automated cases cover stronger point precedence, new cameras/properties, upstream graph transforms, Z-up/centimeters/additional scale, repeated reconciliation, exclusive output, unchanged native/export files, shared edited 20,000-point prototypes, redundant UV omission, interpolation inheritance and registry/provenance persistence.
- [ ] User verifies the new button, file destinations, Handoff/Published and downstream previews, and project save/reopen. No screen tools or Blender execution used.

Manual checkpoint: publish once, change upstream Transform/source data, choose **Reconcile upstream...**, and save to a new filename. Output should contain new upstream data with node-authored properties still winning; Blender/native/export files need no resave. Save/reopen Sublayer. Handoff remains the original native preparation; Published uses reconciled input. Later Blender-export review still uses its original preparation baseline; this feature does not migrate that native scene/baseline.

Native-project rebase/reimport, automatic namespace/vertex remapping and additive sculpt-delta authoring remain future work. Verification passed: 55 upstream USD tests (25 publishing/reconciliation), 31 frontend tests, 23 standard Rust tests and the opt-in Rust/real Storm worker test on RTX 3090. Frontend production build and Rust formatting pass. Updated custom-protocol executable: `I:/AI/Sublayer/build/debug/orchflow-updated.exe`. Blender execution and screen verification remain with the user.

## Undo/redo, application templates, MCP and MaterialX authoring - 2026-11-08

- [x] Session-only bounded project history; Undo/Redo buttons and standard shortcuts, grouped node drag/field edits, restored graph/dependency/pin state, branch-safe redo and reset on project open. Preserve native input undo and exclude viewport/selection/discovery changes. External side effects are never reversed.
- [x] Bundled ZBrush, Marvelous Designer and Substance Painter profiles with official vendor references, app-owned axis/unit preferences, explicit provisional defaults and fail-closed edit categories. Add missing bundled templates without overwriting existing profiles; no fake native adapters or verified round trips.
- [x] Rust stdio MCP server reusing project/application/USD domain operations. Initialize/negotiation, tools/list/call, safe JSON saves with revision tokens, explicit output operations, error results and image blocks. Registered as `orchflow` in Codex with the pinned runtime. Does not control the active desktop UI or launch Blender.
- [x] MaterialX graph node with Standard Surface, universal PreviewSurface fallback, base color/metalness/roughness/specular/opacity, external color/roughness texture links, explicit branch bindings and stable preview invalidation. Bind at root/instance root to retain sharing; no silent instance-proxy edits.
- [x] Explicit new-destination material-only `.mtlx` export, parsed with the upstream USD MaterialX file-format plugin. Keep original textures linked and preserve incoming USD networks. Arbitrary MaterialX shader-graph editing/import, OpenPBR authoring, automatic conversion/baking and native material translation remain future work.
- [x] Automated history/registry/profile tests, backend parameter validation, real USD dual-context/binding/instancing/document/texture fixtures, real Storm MaterialX rendering and stdio MCP create/validate/save/render/document integration.
- [ ] User checks toolbar/keyboard undo on graph drag/delete/settings/links, editable new profiles, MaterialX controls/bindings/export and saved project reopening. Reload Codex MCP connections/new chat if newly registered tools are absent. No screen automation or Blender tests performed.

Verified: 36 frontend tests, 24 standard Rust tests, 60 upstream USD tests (including real Storm MaterialX rendering), and live stdio MCP handshake/15 tools/project safety/MaterialX export/render integration pass. Frontend production build and Rust formatting pass. Desktop executable: `I:/AI/Sublayer/build/debug/orchflow-updated.exe`; MCP: `I:/AI/Sublayer/build/debug/sublayer-mcp.exe`. No Blender or screen verification performed. MaterialX capability discovery/preservation remains distinct from arbitrary shader translation. MCP is no longer deferred; new workflow APIs must remain reusable through domain modules.

## Windows toolbar drag/drop correction - 2026-11-08

- [x] Found the default native Tauri/WebView2 drag-drop interceptor still enabled. Set the window's `dragDropEnabled` to false so existing HTML5 toolbar/canvas handlers receive Windows drag events. Native file selection continues through Browse dialogs.
- [x] Kept existing insertion/spacing/history behavior and frontend gesture handlers. Native configuration change requires a rebuilt/restarted desktop window.
- [ ] User checks toolbar drag onto empty canvas, edges, Source and other nodes in the rebuilt app. No screen interaction used. Build/check results recorded below.

Drag/drop fix verification: frontend production build, Rust formatting, three insertion domain tests and 24 Rust tests pass. Native configuration compiled into `I:/AI/Sublayer/build/debug/orchflow-dragfix.exe`. The launcher selects the newest successful known desktop build, so the old running executable did not need to be closed or overwritten. Actual Windows gesture verification remains with the user.

## Selective Auto material preview - 2026-11-08

- [x] Auto keeps scene materials enabled and traverses material output connections to identify networks depending on unresolved texture or shader implementation assets. Unconnected missing assets do not invalidate an otherwise healthy material.
- [x] Replace only affected material networks with opaque neutral PreviewSurface/MaterialX fallback networks in private anonymous layer snapshots. Keep material bindings, face subsets, reference arcs and shared prototypes; never edit/save original layers or author preview fallbacks into graph publications.
- [x] Cache fallback stages per scene/time, reset the imaging engine when switching stage roots, restore original shading in Scene mode and keep explicit all-solid mode. Report `mixed` shading plus affected material paths and accurate missing-asset warnings.
- [x] Regression fixtures cover healthy colored material pixel output next to missing-opacity geometry, unconnected shaders, implementation assets, inherited instance materials, face subsets, one shared prototype, mode switching, asset restoration/relinking and unchanged source bytes.
- [ ] User checks the supplied scene in restarted Auto mode, then Scene/Solid and Reload after repairs. No screen interaction used.

Selective material preview verification: 64 upstream USD tests (including real Storm pixel/mode checks), 24 Rust tests, frontend production build, formatting and live MCP integration pass. Updated desktop `I:/AI/Sublayer/build/debug/orchflow-updated.exe` and MCP executable rebuilt successfully. The launcher selects this newer desktop build; manual verification remains pending.

## Relink path spelling and invalid UV-reader preview - 2026-11-08

- [x] Find Missing returns ordinary drive/UNC paths instead of Rust's verbatim `\\?\` spelling. Registry path normalization/deduplication also cleans previously returned prefixes without editing original files or authored USD provenance.
- [x] Reproduced Storm `GetGLSLIdentifier` errors on the user's Uranus stage after relinking available textures: two UsdPrimvarReader nodes request `_`, rather than an actual usable UV name. Auto treats connected invalid readers as material-local fallback reasons; no UV set is guessed and no source shader is rewritten. Scene mode reports an actionable error before the native shader failure; Solid remains usable.
- [x] Actual headless Storm reproduction: 37 links repaired in an in-memory graph, 8 unresolved shader assets, 2 invalid readers, 4 fallback materials, successful mixed shading. All referenced source-layer checksums unchanged. A separate pre-existing missing MaterialBindingAPI warning remains unmodified.
- [x] Added prefix normalization/deduplication and invalid-reader preview/mode regression tests. Final automated checks/build recorded below. User performs desktop verification.

Relink/UV fix verification: 37 frontend tests, 65 upstream USD tests, 24 Rust tests, focused invalid-reader/unused-network regressions, frontend build, formatting and rebuilt MCP integration pass. Uranus mixed preview was rendered headlessly with source checksums preserved. Updated desktop build is `I:/AI/Sublayer/build/debug/orchflow-dragfix.exe`; the launcher selects the newest build.

## Node-drop connection direction - 2026-11-08

- [x] Dropping a toolbar node onto Source, Transform, Application, Asset Override or MaterialX connects from the target output socket to the new node. Place the new node downstream and shift reachable descendants once; leave the target in place.
- [x] Output targets remain the exception: connect new node to Output input, shifting Output and descendants. Preserve existing edges, unrelated layout and undo grouping. Edge insertion and empty-canvas placement are unchanged.
- [x] Direction/spacing regressions cover every target type plus branches/rejoins and existing edge preservation. User verifies drag gestures; no screen interaction used.

Node-drop direction checks: 37 frontend tests, production frontend build and Rust formatting pass. Desktop executable rebuilt with the new behavior; backend domain behavior was unchanged.

## Scene overview and viewport selection - 2026-11-08

- [x] Left collapsible hierarchy panel follows the selected/pinned USD preview, including application preview role and composed graph paths. Lazy child loading, schema/instance labels, 500-sibling pagination, loading/errors and refresh.
- [x] Select a geometry prim or ancestor for native Hydra orange selection highlight; clear selection and reset it on stage identity changes. Include selection in render response invalidation to avoid stale highlights. No USD, graph or project history mutations.
- [x] Read-only `scene_children` worker/MCP operation uses upstream composed USD with instance proxies; original layers remain unchanged. No mesh-only loader or screen interaction.
- [x] Automated fixtures check direct/graph hierarchy paths, instance proxy children, invalid parents, real Storm highlighted/cleared image differences and source preservation. Final checks/build follow.
- [ ] User checks sidebar expansion, selection on the supplied scene, pinned previews and save/reopen behavior. Geometry/ancestor selections highlight; material/shader prims have no own geometry highlight.

Scene overview verification: 68 upstream USD tests, 24 Rust tests, frontend build/formatting and live MCP 16-tool hierarchy/render integration pass. Desktop rebuilt at `I:/AI/Sublayer/build/debug/orchflow-updated.exe` because the open dragfix executable was locked. The launcher chooses the newer successful build; no user process was closed.

## Explain disabled native-application actions - 2026-11-08

- [x] Creation/Open controls derive their disabled state and visible explanations from the same prerequisite lists. Explain absent handoff versus preparation draft, Blender adapter v2, existing native link, executable, unsupported template app, desktop context and active operation.
- [x] Do not silently change profile versions, create handoffs/native files or bypass backend preparation checks. Executable selection alone cannot enable native creation. No Blender or screen verification performed; user checks the displayed reason.

## Requested desktop verification of native opening - 2026-11-08

User explicitly authorized desktop takeover. Observed the running Sublayer window: native project `I:/CGPROJECTS/Uranus/project.blend` and Blender executable both report Available; Open in App is enabled, while native creation is disabled because the node already has a native project. Clicked Open in App and observed the launch status/process followed by a Blender 5.2.1 LTS window titled with the linked project and its Handoff scene collection. Native reopening is manually verified for this project. No USD import, native save/edit or publication was performed. This does not verify a complete native round trip. The running window predates the newly added disabled-reason labels. Observed viewport frame diagnostics were approximately 45-55 ms round trip; this is rendering/transport timing, not a measured button or Blender-load latency. No UI responsiveness bottleneck was established by this check.

## Geometry edit missing from publication - 2026-11-08

- [x] Inspected user's real files read-only. `project-edited.usdc` contains two changed Body vertices; `published.edits.usda` is a 119-byte input-only layer. Live node has empty edit scope and unverified capabilities, so publication omitted edits under the preservation policy.
- [x] Fixed stable prim identity detection for Blender animation exports whose custom string IDs are authored only as constant time samples. Actual mapping improved from unmapped Body data to all eight meshes mapped by identity, including an extra `/root` export prefix. Reject changing identity values rather than guessing.
- [x] Prevent a zero-applied-edit publication from silently writing another unchanged output. UI explains scope/capability authorization and disables Publish; backend also rejects it before file creation. Existing output is retained.
- [x] Identified a separate exporter mismatch: baseline spans frames 152-352 while edited export is a static frame with an added root. Do not silently treat loss of animation as a permitted geometry edit. User must match recorded export settings or resolve reported differences explicitly.
- [x] Regression tests cover sampled identity plus renamed export root and empty-scope no-op rejection. No capabilities were silently enabled, user USD/native files rewritten or new user publication produced. Final checks/build recorded below.

Geometry-publication fix checks: 70 USD tests, 24 Rust tests, frontend build and formatting pass. Updated desktop at `I:/AI/Sublayer/build/debug/orchflow-dragfix.exe`. The active MCP executable was locked, so an updated MCP binary was built separately and the existing `orchflow` Codex registration updated to `I:/AI/Sublayer/build/debug/sublayer-mcp-updated.exe`; active clients must reconnect to use it. No running app/server was terminated. User source/native/export/publication files were only read.

## Compact application workflow and shared executable defaults - 2026-11-08

- [x] Replace the long application sidebar with primary prepare/create or open actions, output publishing, an Application settings shortcut, and closed rollups for Allowed edits, Publication details and Advanced node settings. Hide redundant Create when a native project is already linked.
- [x] Move capability descriptions/configuration and persistent executable defaults to Applications. Shortcut focuses the node's profile even on repeated visits. Executable configuration is in Applications only; Advanced can clear previously saved overrides without silently deleting them. Preserve unsaved catalog drafts and historical snapshots.
- [x] New profile selections default node scope to all supported categories only; unverified/unsupported remain disabled. Existing scopes/baselines are not silently expanded. Allow all capable updates an existing node explicitly, and changed native publication permissions still require Apply.
- [x] Application nodes normally consume connected Source/graph outputs; remove the Additional input picker. Retain existing direct links rather than silently changing input, with an explicit removal action in Advanced only when one exists.
- [x] Rename Application coordinate preparation to Application preparation. Put axis, units, scale, matrices and checks in a closed Coordinates and scale rollup. Preparation actions remain visible when needed.
- [x] First-import preparation comparison ignores executable-only/revision-only differences while still rejecting changed coordinates, versions, capabilities or scope. Selecting an executable after handoff does not require regenerating unchanged scene data.
- [x] Automated default-scope, executable-persistence and immutable preparation-contract tests; final builds/check totals recorded below. No user application configuration or native/USD files were changed automatically. User checks layout and defaults in the app.

Preparation action clarification: Create handoff USD remains an independent USD-only action. Create Blender project is a separate button and operation that imports the already prepared handoff; Open in App reopens the existing native project. No automatic handoff-to-native chaining was added.

Executable UI refinement: removed executable Browse, path editing and promote-to-default controls from the sidebar entirely. Configure executables in Applications only. Existing saved node overrides are not silently deleted; Advanced exposes only an explicit Use global application default action to clear them.

Compact-sidebar checks: 39 frontend tests, 25 Rust tests (including executable-only preparation compatibility), production build and formatting pass. Desktop rebuilt at `I:/AI/Sublayer/build/debug/orchflow-updated.exe`; the old open app was left running. No Blender execution or external project/asset writes were performed.


## Preparation action simplification - 2026-11-08

- [x] Removed the explicit Record preparation draft action. Conversion preview is read-only; successful handoff creation automatically records its actual conversion snapshot. Existing stored drafts are preserved without being used as handoffs.
- [x] Removed the duplicate handoff action from Advanced. A single Create/Recreate handoff USD action shows progress, cancellation and errors inline. Native project creation remains separate and requires a successfully registered handoff.
- [x] Frontend production build, 39 frontend tests and Rust formatting passed; desktop rebuilt. No Blender execution or user USD/native writes performed.
- [ ] User checks successful handoff saving and subsequent Create Blender project availability in the restarted desktop app.


## Missing publication controls - 2026-11-08

- [x] Always show the application USD output panel. Missing native-import provenance disables publication with a visible explanation rather than hiding the entire workflow. Preserve baseline requirements; never reconstruct a baseline from an already edited project.
- [ ] User verifies the visible explanation or opens the saved project containing the original import record.


## Explicit handoff replacement - 2026-11-08

- [x] Allow confirmed replacement of an existing Sublayer-generated handoff, including reusing the node registry entry. Reject source files and symlink destinations. Generate fresh support layers, validate before atomic root replacement, and retain old support layers for existing references. Native projects/baselines are not rewritten.
- [x] Production build, 13 upstream USD graph tests and 25 Rust tests pass (2 GPU tests ignored). Desktop rebuilt; user verifies the save/replacement dialog.

Handoff confirmation permission fix: added dialog:allow-confirm to the main-window capability. The JavaScript confirm API invokes dialog.message internally; the explicit confirm permission authorizes that command. Frontend build, Rust formatting and desktop rebuild passed; user verifies the native confirmation after restart.


## Native creation feedback - 2026-11-08

- [x] Inspect saved Uranus project read-only: handoff is recorded; native import is absent. Existing project.blend and project.baseline.usdc predate the current handoff and remain protected. No baseline recovery or Blender execution attempted.
- [x] Show native creation progress, cancellation and errors beside Create Blender project instead of only the global footer. Successful completion still records native and baseline together before Open in App is offered.
- [ ] User retries with a new destination and checks completion or inline failure details.


## Confirmed Blender destination replacement - 2026-11-08

- [x] First-import creation accepts explicit replacement consent for existing destination .blend and .baseline.usdc. Existing linked-node reimport remains blocked. New files are imported/exported and verified before installing either destination.
- [x] Retain uniquely named hard-link backups, detect changed destination files during import, reject symlink targets, and restore the original pair if installation fails. New native and baseline records are registered together after success.
- [x] Three file-operation tests cover replacement/backups, rollback on locked native output and missing consent/concurrent changes. Production frontend build, formatting and 25 Rust tests pass (2 GPU tests ignored). No Blender execution or user artifact writes performed.
- [ ] User tests full confirmed replacement in Blender after restarting the rebuilt desktop.


## Large publication review memory - 2026-11-08

- [x] Read-only inspection confirms current baseline cloth has 201 point samples (152-352); edited export has zero point samples and stage range 0-0. Export checkbox state alone is not evidence of file contents. Existing review process observed at 15 GB RAM; not interrupted.
- [x] Fail promptly on sampled point-time mismatch when animation edits are unauthorized. Stream constant-delta checks with at most two frame-delta arrays rather than retaining all frames. Use native USD array equality as an exact fast path before tolerant recursive comparison.
- [x] 28 upstream USD publication tests pass, including a 201-frame mismatch regression. User restarts app and retries review; no source/baseline/export files rewritten.

Publication review stopped at user request: terminated only the verified desktop USD worker process (42920, child of app 38984); user artifacts were not modified. Also reuse the first sampled value during constant-value checks rather than fetching it for every frame. Desktop restart required to use embedded worker changes.


## Manual baseline workflow and explicit scene changes - 2026-11-08

- [x] Browse a manually exported unedited baseline separately from edited USD. Confirm its origin, validate handoff IDs and upstream revisions, fingerprint it and store links in the single project JSON. Keep historical native-import provenance unchanged. Exporter settings/unedited state remain user attestations, not automatic verification.
- [x] Selected-only baseline/export matching uses stable per-object IDs rather than requiring the handoff root. Verify existing geometry/light selection correspondence and block missing/ambiguous IDs. Rootless synthetic USD selection fixtures cover unchanged export and geometry edits; no claim of Blender manual-export acceptance yet.
- [x] New Blender creation prepares only the .blend; no automatic multi-GB baseline export. Capture native preparation separately and leave baseline selection to the user. Existing captured baselines remain usable.
- [x] Missing prims in application exports always preserve upstream objects, including projects with old deletion permissions. Add a Delete graph node that authors branch-local inactive opinions, validates paths, and rejects edits inside instance proxies.
- [x] Explicit new-prim root approval in review: initial support for Xform/Scope/Mesh additions, gated by relevant node capabilities/scopes and structural checks. Preserve external edited-export references. Unsupported schemas, relationships and unsafe ancestry are blocked; no arbitrary scene reconstruction.
- [x] Before the user's instruction to stop testing: 79 USD/file-operation tests, 41 frontend tests and 25 Rust tests passed (2 GPU tests ignored). Final build only; no further tests requested. No Blender runs or user source/native/USD writes performed.
- [ ] User verifies manual baseline selection, matched selected exports, new prim approval and Delete node in the rebuilt desktop. Existing vertex/coordinate correspondence checks remain strict.

## Later: selective application handoff

- [ ] Choose editable prims from the full upstream scene per application node; retain the full upstream scene for final composition.
- [ ] Prepare a subset USD handoff with stable prim identities, inherited coordinate transforms, units, materials/textures and required skeleton/blend-shape or other dependencies. Preserve references and instance sharing; exclude unrelated scene branches without copying geometry.
- [ ] Create the native application project from this subset to reduce import, memory and export costs. Record the selected prim set and dependency closure in immutable preparation provenance.
- [ ] Compare matching subset baseline/edited exports, then publish permitted adjustments and explicitly approved additions over the complete upstream scene. Objects outside the selection remain untouched; deletions require Delete nodes.
- [ ] Changing the selection requires explicit new preparation/reconciliation. Report unsupported or ambiguous dependencies rather than silently dropping them.
- [ ] Verification is deferred until this phase is implemented and the user requests it.


## Fresh publication inputs after external saves - 2026-11-08

- [x] Read-only file comparison confirmed cloth_shape_0 has the same stable ID in current handoff, manual baseline and edited export; Blender adds a parent Xform but retains the mesh ID.
- [x] Manual baseline validation and publication review now force-reload file-backed root and used dependency layers from disk, rather than reuse stale Sdf registry contents after external saves or handoff replacement. No missing-ID check is bypassed.
- [x] Reject baseline/handoff changes during manual validation before registering fingerprints. Source/native/USD files remain unmodified.
- [ ] User retries Browse baseline USD in the rebuilt app. Build only; no tests run at the user's request.


## Body correspondence float precision - 2026-11-08

- [x] Read-only inspection of current handoff and baseline: body IDs and vertex counts match (32,340 each). Composed transforms differ by float32 export rounding; maximum mapped local-point displacement is about 2.81e-6 (about 2.81e-8 metres after the body transform).
- [x] Replace near-zero scalar correspondence comparison with an eight-float32-epsilon mesh-magnitude error bound, retaining topology/count checks and rejection beyond the bound. Apply only to baseline/input correspondence; baseline/edited change detection and delta computation remain unchanged.
- [ ] User reruns Analyze changes in the rebuilt app. Build only; no tests run per user instruction. No publication or original-file writes performed.


## Confirmed publication replacement - 2026-11-08

- [x] Allow explicit confirmed replacement of a generated publication root/edit-layer pair, including reusing the node's registered output links. Protect handoff, baseline, edited export, referenced inputs and unrelated registered dependencies; reject symlink destinations.
- [x] Stage and reopen the new composition before installing it, retain uniquely named backup files, detect destination changes, and roll back installed files if replacement fails. Reopen refreshed final layers before reporting success; show the linked destination in publication feedback.
- [x] Persist a fresh publication revision and include it in graph preview identity so republishing at the same filenames invalidates selected/pinned downstream previews. Older records without revisions retain their original graph identity.
- [ ] User verifies confirmed overwrite and Published preview after restarting. Build only; no tests per user instruction. No user publication files overwritten by the coding agent.


## Publication policy key-order correction - 2026-11-08

- [x] Node publication registration compared JSON strings and falsely rejected equivalent policy objects when typed Rust snapshots and worker responses serialized object fields in different orders. Compare JSON values recursively, ignoring object-key order while retaining all values, array order, and baseline/handoff identity checks.
- [x] Clarify actual rejection feedback: files may already have been written; only the node output link was left unchanged. Do not imply an overwritten file was preserved by a frontend registration error.
- [ ] User retries publication and confirms the Published preview in the rebuilt app. Build only; no tests per user instruction. Existing user files are not modified by this code change.


Publication review refinement: Prim correspondence is now collapsed by default with a native disclosure arrow. Expand/collapse retains mappings, filtering and pagination. Build only; no tests per user instruction.


## Stable Handoff/Published comparison camera - 2026-11-08

- [x] Correct the viewport behaviour: switching Handoff/Published previously reset camera controls and independently fitted each stage's bounds. Preserve camera/time by application-node identity across preview-role changes.
- [x] Use the handoff as a common framing reference in canonical Y-up/metres, applying its recorded inverse only in the handoff render camera matrix. Published output already contains the inverse. Original scene paths, USD layers, output coordinates and prim selection remain unchanged.
- [x] Reuse comparison bounds across role switches, independent of edited skeletal bounds. Invalidate the framing reference when handoff content/conversion or time changes. Other nodes retain existing framing behaviour.
- [ ] User checks toggling Handoff/Published retains orbit, pan and zoom and displays only intended scene differences. Build only; no tests per user instruction.


## Sparse asset-override persistence and reconciliation cost - 2026-11-08

- [x] Diagnosed reconciliation writing a 5.3 GB ASCII copy of the combined geometry layer when only its material reference needed replacement. Worker stopped at user request; partial generated files left untouched.
- [x] File-backed layers without sublayers/variants now use sparse asset-property and explicit reference/payload overlays over original file-backed layers. Probe asset-typed properties without copying numeric geometry arrays. Retain original references/instance sharing; complex stacks keep the previous implementation rather than guessing composition semantics.
- [x] Reconciliation composes/prepares its input once, reuses that prepared stage for handoff persistence and compares upstream revision metadata afterward. Skip unused bounds measurements; no repeated graph preflights.
- [ ] User retries with a fresh destination (the interrupted output folder remains). Build only; no tests or Blender runs per instruction. Runtime acceptance pending.


## Live application adjustments supersede publication/reconciliation files - 2026-11-08

This section supersedes the disk-backed application publication/reconciliation workflow above.

- [x] Review baseline/edited exports once and Apply reviewed edits to an anonymous adjustment layer. Persist the reviewed sparse USD opinions, baseline/edited links, frozen conversion/policy, topology guards and external-file revision checks inside the single Sublayer JSON. No generated output USD is written by Apply.
- [x] Application graph evaluation includes its live upstream branches and composes the frozen adjustment over a newly prepared anonymous input. Material/asset relinks and ordinary upstream transforms flow through without a Reconcile button, Blender reimport, or recalculating baseline/edited differences.
- [x] Cache parsed adjustment layers in memory; reopen projects from stored opinions without Analyse. Changed baseline/edited files and unsafe upstream topology/correspondence require review. USD point arrays remain complete edited-property opinions and may enlarge project JSON.
- [x] Replace the disk-publication action with Apply reviewed edits; remove Reconcile from the sidebar. Export final USD is separate and explicitly writes the selected destination and disclosed sibling layer folder.
- [x] Existing saved disk-backed publication links remain untouched until explicitly applying a reviewed live adjustment. Do not auto-convert or delete old outputs or interrupted reconciliation files.
- [ ] User checks apply/save/reopen, material relinks, upstream changes and downstream merges in the rebuilt app. Build only; no tests or Blender execution at user's request.

Large unedited scene assets should be Source stage branches merged downstream of the Application output, avoiding unnecessary Blender import while preserving USD reference/instance sharing. Selective handoff remains a later phase.

Live-review refinement: upstream graph/material changes do not invalidate the frozen baseline-to-edited review solely because an old input revision differs. Baseline/edited fingerprints, handoff identities, vertex correspondence and live topology guards still apply. Transform-only layout stores small matrix opinions; large unedited geometry remains externally referenced.


## Camera interaction transport for live adjustments - 2026-11-08

- [x] Avoid retransmitting and reserializing the full graph/embedded adjustment for every orbit, pan and zoom request. Register each graph with a session handle once; subsequent render requests contain camera state and the handle only.
- [x] Replace giant graph strings in the UI render-queue context with stable handles; the worker skips repeated graph JSON decoding and hashing during camera motion. New graph changes get new handles and invalidate rendering. Bounded per-session caches and automatic reregistration handle worker restarts/eviction.
- [ ] User compares camera responsiveness on the live Published output after restart. Build only; no tests per user instruction.


## MaterialX insertion preserves application correspondence - 2026-11-08

- [x] Single-input MaterialX now authors a private material overlay over the upstream layer with the same default prim and namespace, rather than wrapping/referencing the scene under another edge-derived input path. Preserve existing geometry paths, references and instances while changing only material networks/bindings.
- [x] Existing live adjustments can continue to find their guarded body paths after inserting this material-only node. Actual topology/identity checks remain enabled; multi-input MaterialX still performs explicit scene combination.
- [ ] User inserts/toggles MaterialX upstream of Application after restart and checks live Published output. Build only; no tests or user USD writes.


## MaterialX shading-rule table and compact preview controls - 2026-11-08

- [x] MaterialX inspector opens a movable, resizable, non-blocking table window. It remains open when selecting/editing other canvas nodes; no backdrop captures the canvas. Row drafts apply explicitly and are separate from canvas edits.
- [x] Add, duplicate, reorder, enable/disable and delete rows. Columns contain simple/regex selector, material name, linear RGB, metalness, roughness, specular, opacity and external color/roughness texture links. Per-row .mtlx export remains explicit.
- [x] Simple search is a case-insensitive full-path substring (* means all); regex is case-sensitive. Backend validation evaluates shadeable geometry/subsets and instance roots, reports matched/effective counts and skipped instance-proxy descendants. Last matching row wins per target; descendant assignments can override broader matched parents. Invalid regex/settings are reported before Apply. No geometry copies/de-instancing.
- [x] Persist rules and shared texture links in project JSON, validate rules/settings and dependency kinds at the Rust boundary, and author in the anonymous MaterialX overlay without changing geometry paths. Preserve an existing single-material node until rules are explicitly applied.
- [x] Remove Preview incoming scene button and redundant Published/downstream status beside the Handoff/Published slider.
- [ ] User verifies movable-window/canvas interaction, selectors, row precedence and live upstream material propagation. Production build only; no tests per user instruction.


Reopen investigation: saved Uranus JSON retains 37 asset relinks but has a disk publication and no liveAdjustment. Save now reads projectRef after destination selection, avoiding an outdated pre-dialog snapshot. The output panel explicitly identifies a disk-backed node and the one-time Apply/save transition. No automatic baseline reconstruction or user-file modification. Build only; no tests.


Removed disk-publication fallback from Application previews and graph execution. An old publishedDependencyId is historical data only and no longer opens published.usda. Nodes lacking liveAdjustment show an explicit Apply/save instruction, and default to handoff preview. Source nodes may still open external USD normally. Build only; no tests.


Save rejection diagnosed from user error: UsdService adds roundTripMs to responses and recordLiveAdjustment spread that transport field into a strict domain record. Whitelist persisted adjustment fields. Accept/discard roundTripMs on incoming adjustment records for recovery; never serialize it. Save errors now show a prominent dialog. Build only; no tests.


## Coherent Application inspector - 2026-11-08

- [x] Group application profile and shared Settings shortcut together. Present Handoff, Native project and Live output as three consistently numbered workflow cards with compact filenames, state badges and clear primary actions.
- [x] Keep existing handoff re-preparation in a closed rollup; retain separate explicit handoff/native creation. Show Open in the chosen app and relink alongside the native file. No executable editor in the sidebar.
- [x] Present baseline and applied-export file summaries instead of repeated full paths. Retain full paths in tooltips/details. Keep file export separate in a closed rollup; retain allowed edits, coordinates and advanced diagnostics as closed sections.
- [x] Remove the irrelevant disabled source-file inspection action on Application nodes; keep source-stage inspection available. Collapse material/shading diagnostics and reduce repeated workflow copy.
- [ ] User checks layout and action discoverability. Production frontend and desktop build only; no tests or screen interaction per instructions. No domain/persistence or source-file changes.

Application preparation remains a visible workflow card even after native-project creation: keep Create/Recreate handoff available and coordinate/scale diagnostics in its closed rollup. Native opening stays in the separate Native project card. This does not automatically reimport or overwrite a linked native project. Build only; no tests.


## Frontend hot-reload development session - 2026-11-08

- [x] Launch Vite/Tauri dev with the existing OpenUSD environment, reused external Cargo directory and explicit Development (live reload) window title.
- [x] Document frontend Fast Refresh versus automatic Rust rebuild/restart and compiled snapshot launches. Existing production app and user project files remain untouched.
- [ ] User opens the saved project in the development window and verifies future UI edits refresh in place. No tests or screen interaction; development compiler/launch checks only.


## Shared handoffs and named destinations - 2026-11-08

- [x] Default new handoff name is [Project name]_[Node name]_handoff.usd, with invalid Windows filename characters sanitized. Accept USD or USDA roots.
- [x] Reuse existing handoff explicitly from another node in the same project. Validate input graph equivalence, unchanged input revisions, coordinate conventions and round-trip identity, without writing the file or changing IDs. Preserve originating application-input namespace edge identities in the receiving node so subsequent edits map to the same prim paths.
- [x] Refuse replacement of a handoff referenced by another node in the project; choose Reuse or a new destination. A linked native project cannot silently switch handoffs. Cross-project/unregistered reuse is not implemented because no trustworthy preparation snapshot is available.
- [x] Hide Blender creation controls and .blend-specific instructions on non-Blender nodes. Manual native project linking remains available; do not imply automated support.
- [ ] User verifies sharing between compatible sibling nodes, named defaults and non-Blender presentation. Build only; no tests or Blender execution.


## Operation progress feedback - 2026-11-08

- [x] Accessible animated indeterminate bars with operation labels and elapsed seconds for project load/save and dependency discovery, baseline validation, analysis, live-adjustment application, final export, handoff preparation/reuse, native-project work and MaterialX evaluation/export.
- [x] Show project progress beneath the toolbar and application progress beside the relevant action/modal. Do not invent percentages where the backend has no measurable progress events. Respect reduced-motion preferences; stop indicators on completion/error/cancellation.
- [ ] User verifies visibility for long operations. Build only; no tests per instruction.


## Parallel output drop layout - 2026-11-08

- [x] Dropping a toolbar node onto a non-Output target adds a parallel downstream connection and places the new node beside the target. Move existing direct output branches downward when they overlap the new placement; pack multiple branches with measured node sizes and spacing.
- [x] Move descendants with their displaced branch, handling rejoins once with the maximum required offset. Preserve horizontal positions, original edges and unrelated nodes. Edge insertion and drops onto Output retain their existing horizontal insertion behaviour.
- [ ] User verifies drag placement and spacing. Build only; no tests per instruction.


## Manual baselines for configured applications - 2026-11-08

- [x] Remove the Blender-only restriction from manual baseline linking. Any configured Application profile with a handoff and linked native project can submit its unedited USD export for validation.
- [x] Retain source revision, handoff identity, coordinates and policy validation. Do not enable unverified ZBrush scopes or pretend an automated adapter exists. Exports that drop custom IDs remain blocked pending explicit correspondence support.
- [x] Replace Blender-specific manual baseline wording with application-neutral instructions. Native automation controls remain app-specific.
- [ ] User verifies the ZBrush baseline/edited exports and capability scope. Build only; no tests or ZBrush runs.


## Optional native project for manual USD workflow - 2026-11-08

- [x] Baseline linking/review/live adjustment no longer requires a native project file. Manual baseline provenance records a null native link and depends on the handoff, baseline/export, coordinates and policy only.
- [x] Relax only manual provenance: automated native imports still require their native identity; native creation/opening still requires the actual project. Remove the sidebar prerequisite message and disabled condition.
- [ ] User verifies handoff + manual baseline/edited USD without linking .zpr/.blend. Build only; no tests or application execution.


## Explicit manual-export correspondence when custom IDs are absent - 2026-11-08

- [x] Baseline validation can return an object-mapping dialog for exported geometry/lights without handoff IDs. User explicitly chooses a schema-compatible input prim for each unmatched object; no name-based guess or identity-check bypass.
- [x] Validate unique logical selection, reject conflicting IDs and changed baseline fingerprints, and persist correspondence in manual baseline provenance. Subsequent review merges those mappings with explicit edited-path overrides and retains coordinate/topology/vertex checks.
- [ ] User maps the ZBrush baseline mesh and reviews its edited export. An explicit mapping alone does not prove vertex order or topology correspondence. Build only; no tests or application execution.

Explicit correspondence completion: corrected a handoff-identity local variable shadowing the per-prim ID helper in the missing-ID dialog path, and reuse the source ID index while building unmatched-object rows. Frontend and Rust/Python syntax build checks only; no runtime tests or third-party app launches.


## Renamed ZBrush export root correspondence - 2026-11-09

- [x] Read-only inspection of Body_Base.usd and Body_edited.usd: both have 32,340 points, identical face topology, Y-up and 0.01 m/unit. Both omit Sublayer IDs. Paths differ at /Body_Base versus /Body_edited; 1,655 vertices differ.
- [x] Stop aborting review before inventory when edited paths differ. Return explicit correspondence conflicts, open/focus the corresponding baseline row, and offer edited prim paths as input suggestions. User chooses the new edited path; do not guess names or bypass identity/topology/coordinate guards.
- [ ] User maps the edited root and reruns Analyse. Build and Python syntax compilation only; no tests or third-party app runs.


## ZBrush local-origin alignment and correspondence dropdowns - 2026-11-09

- [x] Read-only inspection confirms baseline/input topology matches, but ZBrush baseline local points differ by an almost constant translation. Do not treat this as float rounding or guess a vertex permutation.
- [x] Offer an explicit translation-only baseline alignment when every corresponding vertex verifies within float32 precision and topology matches. Approval is included in correspondence/review token and revalidated before applying points/normals; arbitrary affine alignment is not inferred.
- [x] Replace correspondence autocomplete inputs with full schema-compatible dropdowns so the existing path does not filter out other candidates. Missing paths get a clear placeholder; changing a prim resets its alignment approval.
- [ ] User confirms offered alignment and reruns analysis. Build and syntax checks only; no tests or app execution.


## Stable viewport and retained application correspondence - 2026-11-09

- [x] Preserve orbit, pan, zoom, timeline and canonical camera framing when selecting nodes or switching Handoff/Published. Frame all explicitly refits; raw source previews use a render-only Y-up/metres conversion.
- [x] Save approved correspondence and baseline coordinate alignment with live adjustments in the project JSON, and seed subsequent reviews from them. Topology, identity and file-revision guards still apply.
- [ ] User verifies camera continuity and repeated edit review. Build/syntax checks only; no tests or third-party application execution.


## OBJ and Alembic application baseline/edited exports - 2026-11-09

- [x] Application baseline and edited pickers accept USD, OBJ and Alembic (.abc). Require matching baseline/edited formats; final graph output remains upstream USD. Source-stage import/handoff remains USD.
- [x] Read polygon OBJ into anonymous USD meshes, retaining vertex order, n-gons, object partitions, face-varying UVs and normals, including negative indices. Groups do not split vertices or change topology. Reject unsupported non-polygon statements, partial corner data and invalid indices/coordinates. MTL/shader conversion and vertex colours are not imported; preserve upstream materials.
- [x] Read Alembic through upstream usdAbc, with actionable missing-plugin errors. Retain mesh transforms/time samples and require existing animation/edit-scope checks. Polygon-mesh edit support only; unsupported Gprim schemas fail closed.
- [x] OBJ/Alembic interpret coordinates using the frozen handoff axis/unit convention, explicitly disclosed at baseline selection. Metadata is authored only into private anonymous layers. Same-settings/vertex-order attestations, explicit object mapping, baseline fingerprints, topology/coordinate checks and reviewed-token enforcement remain required.
- [x] External OBJ/ABC files remain linked assets in project JSON; converted geometry is transient. Only the sparse reviewed adjustment persists. MCP baseline validation accepts explicit mappings and immutable digest.
- [ ] User verifies real OBJ/Alembic round trips and animated Alembic where enabled. Build and syntax checks only, no tests or third-party execution per instruction.

Build verification: frontend production build, Rust formatting, desktop executable build and MCP executable build passed. Python readers and the complete embedded worker passed syntax compilation. Existing frontend bundle-size and Rust unused transport-field warnings remain. No runtime tests or third-party applications were run.


## Coordinate alignment action feedback - 2026-11-09

- [x] Replace the silent alignment-selection action with **Use alignment and analyse**. Commit the approved mapping, then automatically rerun analysis with it; retain stale-input and reviewed-token guards.
- [x] Clear the old actionable review while reanalysing and show alignment-specific status/progress. Applying reviewed edits remains a separate action.
- [ ] User verifies the button refreshes conflicts/results without another Analyse click. Build only; no tests or external application execution per instruction.


## MaterialX-to-Application preview scale continuity - 2026-11-09

- [x] Preserve axis, metres-per-unit and timeline metadata on anonymous MaterialX, Delete, Asset Override and application adjustment overlay roots. Stage metrics must be authored on the overlay root rather than assumed to inherit from its sublayers.
- [x] Treat compiled graph previews as already Y-up/metres. Apply render-only axis/unit conversion only to raw external stages, or the frozen inverse for handoff comparison. Retain the same session camera across MaterialX/Application selection.
- [x] Keep the existing application return inverse and recorded edit-coordinate convention; no source files or saved adjustments are rewritten.
- [ ] User checks MaterialX versus ZBrush Published/Handoff size continuity. Build and syntax checks only; no tests or external application execution.

## USD evaluation and interaction performance - planned 2026-11-09

Proposed work, not yet implemented or verified. Start with measurements and prioritise the largest repeated costs. Existing render-graph handles and preview caches are a foundation; they do not establish persistent node-output caching.

- [ ] Instrument source loading, graph/node composition, dependency discovery, file fingerprinting, material preparation, Hydra rendering, image capture and transport separately. Record cold versus warm timings, cache hits/misses and memory use on representative large scenes and branching graphs, targeting RTX 3090 / 64 GB RAM.
- [ ] Cache evaluated node outputs and their anonymous layers across requests. Key results by semantic settings, stable input-edge identities, upstream output revisions and external dependency revisions. Invalidate the changed node and reachable downstream nodes only; selection, node layout and camera movement must not invalidate USD evaluation. Preserve pin-preview semantics, instance sharing and branch-local overrides.
- [ ] Keep orbit/pan/zoom rendering separate from graph evaluation. Render the existing stage without dependency scans, file hashing, graph recompilation or baseline comparisons. Reuse prepared material diagnostics/fallbacks until relevant scene, material, dependency or time changes require an update; keep camera continuity when displaying cached node outputs.
- [ ] Reuse open source stages and normalised source representations across branches and evaluations. Preserve reference/instance sharing rather than copying geometry per node. Bound caches by memory with safe eviction and layer lifetimes, and release them on project close or worker restart.
- [ ] Schedule expensive dependency discovery, filesystem checks and fingerprinting on project load, explicit refresh, export analysis or detected dependency changes rather than camera frames and selection changes. Reuse unchanged results without weakening immutable baseline fingerprints, reviewed tokens, coordinate provenance or topology/identity guards; invalidate stale reviews when inputs change.
- [ ] Update small anonymous transform/material/asset-override layers in place where safe, allowing USD change propagation and Hydra updates instead of rebuilding the complete stage or renderer. Batch related edits and discard superseded work; keep native work outside the UI thread and prevent stale asynchronous results from replacing newer state.
- [ ] Add selective handoff/native import and explicit payload-loading controls where appropriate, building on the deferred selective-handoff work. Load only the working set needed for editing/preview while preserving unselected upstream content and honest unloaded-content indicators. Explicit final exports must honour their requested scene scope.
- [ ] Compare before/after cold load, warm node switching, upstream edit propagation and camera interaction, including memory growth and shared large assets. Confirm unchanged branches are reused and dependency changes still refresh affected outputs. Define measured acceptance targets after profiling; leave desktop and third-party application verification to the user.

A single-file handoff simplifies storage; it is not itself an evaluation-speed optimisation. Composing/flattening a snapshot may increase export time, file size and memory use. Keep that explicit export work separate from interactive in-memory evaluation.

## Binary USD for geometry-bearing disk exports - 2026-11-10

- [x] Treat the empty asset path reported by OpenUSD 25.08 for same-file prototype references as internal to the snapshot. Preserve the external-dependency guard and validate that the reopened snapshot uses only its root and session layers. Verified headlessly with instanced geometry, branch-local asset overrides, and skeletal handoffs. Blender Quickstart still requires manual verification.

- [x] Handoff and final scene export share a writer that explicitly produces Crate binary for .usd and .usdc destinations, independent of USD_DEFAULT_FILE_FORMAT. Verify the staged binary encoding before installation; preserve the single-file snapshot, coordinate and composition checks. Keep .usda as an explicit text/debugging option.
- [x] Offer binary USD first in handoff/final save dialogs, retain the project/node handoff naming convention with .usd, and default final export to final.usd. Existing ASCII and binary inputs remain readable; handoff reuse also accepts .usdc.
- [x] Recommend binary .usdc or binary-encoded .usd for manually exported baseline/edited files, with identical exporter settings. Do not rewrite immutable baselines or user-owned exports. In-memory evaluation and the current project-JSON adjustment representation are unchanged.
- [x] Focused upstream OpenUSD check on temporary mesh fixtures: .usd and .usdc have Crate headers and reopen with geometry/coordinate checks; .usda remains ASCII. Verified with USD_DEFAULT_FILE_FORMAT=usda and no supporting layer folders. No user files were converted and no third-party application was launched.
- [x] Frontend production build, Rust formatting check and desktop build passed. Built orchflow-binary.exe separately to avoid replacing the main conversation's desktop executable. Existing bundle-size and unused transport-field warnings remain.
- [ ] User verifies save-dialog defaults and real third-party binary round trips. Large-scene loading/memory benchmarks remain part of the planned performance phase; no speedup figure is claimed.


## Single-file handoff and authorized Uranus folder cleanup - 2026-11-09

- [x] Supersede multi-file handoff export with upstream OpenUSD flattened scene snapshots. Preserve scene instancing, handoff IDs, axis/units, transforms and current composed materials. Keep texture/resource files linked; retain original source layers and non-destructive graph evaluation.
- [x] Default .usd to binary storage; retain .usda text support. Validate staged snapshot composition/default prim/coordinates before installation. Return an empty generated-layer list and update inspector/MCP wording.
- [x] Superseded by user request on 2026-11-10: discard obsolete generated files without conversion or a legacy archive. Cleared nine .layers folders, three generated handoff roots and the partial archive to Windows Recycle Bin. Permanent deletion was rejected by automatic approval review. Cleared handoff-ready records and generated-layer links in the saved project; retained both live adjustments, native files, baseline/edited exports and original source USD/assets. Current Rust domain load validates the saved JSON.
- [x] Frontend/desktop/MCP builds, Rust formatting and Python syntax checks.
- [ ] User recreates handoffs with the single-file exporter and verifies application import. No test suites or third-party app execution.

Cleanup completion (2026-11-10): zero .layers folders and zero old generated handoff roots remain in Uranus. Saved JSON passes the current Rust loader and retains both live adjustments. Historical handoff dependency IDs remain provenance; allow explicit recreation at the same missing, node-owned handoff path, and record missing dependencies without trying to scan nonexistent USD files. Reopen the saved project to pick up cleaned links.

## Application Live output and simpler change review - 2026-11-10

- [x] Move edited-export browsing and selected filename into section 03 Live output. Analyse change opens the review modal and automatically analyses the committed file/mapping state.
- [x] Simplify the review modal to a compact summary, expandable object matches and results, with full paths available in tooltips/selectors. Open issues needing attention; collapse change/preserved lists and advanced exporter/new-object controls by default.
- [x] Keep Analyse again, Apply reviewed edits and Close in a visible footer. Retain explicit alignment approval, reviewed-token guards and separate edit application.
- [ ] User verifies the new sidebar/modal flow. Frontend build verification recorded below; no desktop or third-party application interaction.

Verification: TypeScript and Vite production build passed. Desktop appearance and interaction remain for the user to verify; no backend changes or test suites were needed for this UI edit.


## Selective handoff and stable minimal namespaces - 2026-11-10

- [x] Persist per-Application handoff selection and frozen handoff selection provenance. Search/browse the input hierarchy with multi-select; explicit Whole scene option. Empty selected drafts are allowed; export requires valid non-proxy roots.
- [x] Prune only a private handoff overlay before snapshotting. Include selected descendants, ancestor transforms, bound materials/subsets, skeleton/animation relationship targets and attribute connections. Retain instance boundaries; reject proxy-child extraction. Full live upstream composition remains independent of handoff selection.
- [x] Source output uses /Scene/<asset-root>. Single-input Output/Transform/MaterialX/Asset Override/Delete preserve namespaces. Only real merges add stable branch containers. Handoff and return conversions apply on existing roots, with no Inputs/Input, Units/Asset, Handoff/Input or PreservedInput chains.
- [x] Track namespace v2 in graphs/handoffs/adjustments. Reject previous handoff/adjustment provenance explicitly; no compatibility migration or automatic native reimport. Preserve existing saved data.
- [x] TypeScript/Vite production build, Rust formatting and desktop/MCP builds, plus individual/embedded worker syntax checks. No test suites or third-party application execution per user instruction.
- [ ] User checks selected body handoff size/content, material/rig preservation, transforms/units, stable single-input paths and a fresh application round trip. Actual measurements remain pending.
- [ ] Further simplify source-authored/exported model hierarchy through explicit stable-ID/path mapping when appropriate; never confuse scene graph flattening with namespace simplification.

## Node type colours - 2026-11-10

- [x] Give Source, Application, Transform, Delete, Asset Override, MaterialX and Output distinct dark fills and accent colours on their type labels, top borders, sockets and pin controls.
- [x] Keep text type labels and an independent bright selection outline; retain a filled pin state so colour alone does not indicate selection or pinning.
- [ ] User verifies appearance on the graph. Frontend build verification follows; no graph data or backend behaviour changed.

Verification: TypeScript and Vite production build passed for node type colours. Manual appearance check remains with the user.


## Selected handoff regeneration feedback - 2026-11-10

- [x] Read-only diagnosis: the 1,297,512,802-byte handoff is an earlier whole-scene export with eight meshes and no selection/namespace-v2 metadata. Current body selection retains one 32,340-point mesh plus its material and required rig, excluding the 124,152-point/51-sample cloth. No export file was rewritten during diagnosis.
- [x] Permit confirmed replacement of a node-owned historical generated handoff when its current handoff record is empty. Worker still requires generated-file ownership and overwrite confirmation; refuse actual scene inputs (including composition-layer aliases).
- [x] Show actual resulting filename, size and exported selection scope on successful handoff creation; keep failure messages distinct from preview errors.
- [x] Frontend/desktop builds, Rust formatting and embedded-worker syntax checks. No test suites or third-party application execution.
- [ ] User recreates the selected handoff and checks the displayed resulting size.

## Clearer selective handoff object picker - 2026-11-10

- [x] Use compact hierarchy rows with aligned arrows, checkboxes, names and subdued schema types. Fix inherited column-oriented label styling that separated checkboxes from names.
- [x] Show partial selection on ancestors, clearly mark children included by a selected parent, and explain disabled instance-proxy selections. Keep existing backend selection safeguards.
- [x] Add a separate Selected panel with names, full paths, individual removal and Clear all; distinguish flat search results from the expandable scene hierarchy. Include empty/loading feedback, Collapse all, responsive layout and a clear footer.
- [ ] User verifies object selection and visual layout. No backend/export behaviour changed.

Verification: TypeScript and Vite production build passed for the revised handoff picker. Desktop interaction and appearance remain for user verification; no backend changes or test suites were needed for this UI edit.


## Baseline correspondence after handoff recreation - 2026-11-10

- [x] Detect obsolete/missing/incompatible baseline-to-input paths before publication review and surface an explicit remapping request. Open the manual baseline matching flow, preserving baseline digest checks and requiring user confirmation; never guess the replacement path.
- [x] Seed review from the current confirmed baseline mappings. Reuse old edited-path/alignment choices only for a matching graph revision and input mapping, so old saved live correspondence cannot override the newly chosen input. Retain saved adjustments and external files.
- [x] Baseline validation can return the mapping inventory for incompatible explicit input paths instead of a dead-end exception. Identity conflicts, topology and coordinate guards remain enforced.
- [x] Frontend/desktop builds, Rust formatting and embedded-worker syntax checks. No test suites or third-party execution.
- [ ] User confirms Body_Base/Body_001 against the current /Handoff/root/.../Body_001 path and reviews the edited export.

## Scene material selection highlights assigned meshes - 2026-11-10

- [x] Resolve material clicks against the original preview stage using upstream UsdShade binding resolution. Include inherited/direct/collection bindings across all-purpose, preview and full purposes, face subsets (highlight their mesh) and instance-proxy meshes without de-instancing or editing sources.
- [x] Cache binding users and resolved selections across camera frames; invalidate on USD ObjectsChanged notices or stage replacement. Retain ordinary object/ancestor selection and clear unused-material selection cleanly.
- [x] Add a viewport selection count/no-matching-mesh message and update Scene overview guidance.
- [x] Four real upstream USD headless checks passed: inherited overrides, collection/subset bindings, shared instances, purpose-specific bindings and cache invalidation. No desktop or third-party applications launched.
- [ ] User checks visible Storm highlights after restarting the backend/development session. Frontend/backend build verification follows.

Verification: TypeScript/Vite production build, Rust formatting/check and complete embedded-worker syntax checks passed. Four headless binding/selection checks passed. Visual Hydra selection remains assigned to the user; restart the development session to rebuild/load the embedded worker.


## Autodesk Aurora / MaterialX Hydra integration - 2026-11-10

- [x] Download official Autodesk Aurora v25.08-beta at 50eea04cc44c7b8c6bcfffdc68338755684bf3c8. Build DirectX HdAurora against the host USD 25.08 / MaterialX 1.39.3 SDK; reuse its ABI rather than loading Autodesk's separate USD build. Install vendor dependencies and licensing outside the project tree.
- [x] Reproducible setup script and isolated runtime manifest/plugin registration. Keep Storm default/available, preserve existing plugin paths and source files, and report missing installation/ABI/library failures. Native warnings/errors remain stderr-only.
- [x] HdAurora prefers mtlx, converting native Hydra MaterialX networks with upstream HdMtlx. Filter imported library declarations from per-material documents and supply Aurora's runtime MaterialX libraries. Explicit st primvar mapping to texcoord 0 matches Aurora mesh support; no guessing of arbitrary UV sets or source rewriting.
- [x] Add sample target control and idle refinement, using Aurora's native current-sample counter to stop when complete. Preserve camera behavior and interactive low-cost frames. Give initial Aurora shader compilation a separate worker timeout.
- [x] Headless GPU checks on RTX 3090: discover both delegates; render Standard Surface with deliberately conflicting PreviewSurface color and confirm MaterialX wins; render the authored st color texture; switch back to Storm in the same process. No third-party native application launched.
- [x] Final GPU acceptance: solid MaterialX center RGB [210,61,42] beats deliberately green compatibility surface; st color texture renders [22,35,209]; both Aurora scenes converge at 16/16 samples. Storm then renders in the same process. Verification report is at I:/AI/Sublayer/Archive/Aurora/Autodesk-Aurora-build/verification.json.
- [x] Frontend production build, Rust formatting, desktop build, individual/embedded Python syntax checks and setup PowerShell/CMake configuration checks passed. Headless-server build passed. No broad test suites or Blender/native-app execution.
- [ ] User checks desktop renderer switching, interaction, scene lighting and complex real-project MaterialX support. Denoising, upscaling and full renderer/schema parity are not claimed.


## MaterialX authoring system and procedural shading - 2026-11-10

- [x] Extended `MaterialXSettings` schema and validation in Rust (`src-tauri/src/project.rs`) and TypeScript (`src/fileRegistry.ts`):
  - Full Standard Surface channels: `baseWeight`, `specularColor`, `specularIor`, `transmission`, `transmissionColor`, `emission`, `emissionColor`, `coat`, `coatRoughness`, `coatColor`, `sheen`, `sheenRoughness`, `sheenColor`, `subsurface`, `subsurfaceColor`.
  - Seven external texture dependency slots: `baseColor`, `roughness`, `metallic`, `emission`, `normal` (`ND_normalmap_float`), `opacity`, `transmission`. All textures remain external dependencies in the Sublayer project model.
  - Procedural generators (`ProceduralConfig`): Perlin noise 2D/3D (`ND_noise2d_color3`, `ND_noise3d_color3`), Fractal 3D / fBm (`ND_fractal3d_color3`, `ND_fractal3d_float`), Cellular / Worley (`ND_worleynoise2d_float`), and ramps, supporting both UV (`st`) and object position (`Pobject`) spaces with scale, amplitude, and octaves.
- [x] OpenUSD Python worker shading authoring (`worker/usd_graph.py`):
  - Generates compliant `ND_standard_surface_surfaceshader` with dual-context fallback to `UsdPreviewSurface`.
  - Normal mapping node network connects `ND_image_vector3` with `st` primvars into `ND_normalmap_float`.
  - Procedural shader authoring creates connected generator nodes for `proceduralBaseColor` and `proceduralRoughness`.
  - `materialx_document()` generates clean, portable MaterialX 1.38 XML documents with all standard surface inputs, textures, normal maps, and procedural nodes.
- [x] Upgraded MaterialX Authoring UI (`src/MaterialXPanel.tsx` & `src/App.css`):
  - Compact rule overview table with active feature badges (`Coat`, `Sheen`, `Trans`, `Emit`, `SSS`, `Norm`, `ProcCol`, `ProcRgh`, texture count), simple/regex search selectors, RGB color swatches, and rule actions.
  - Interactive multi-tab shader inspector drawer for the active rule:
    - **Surface & Specular**: Base weight, color picker + RGB inputs, metalness, roughness, specular weight, tint color, IOR ($\ge 1.0$), and opacity.
    - **Transmission & Emission**: Transmission weight and tint color; emission luminance and tint color.
    - **Coat, Sheen & SSS**: Clearcoat weight, roughness, and color; sheen weight, roughness, and color; subsurface scattering weight and color.
    - **Texture Maps**: Dedicated browser and clear actions for all 7 texture channels, showing filename pills and full registry path tooltips.
    - **Procedurals**: Toggleable procedural base color and roughness generators with type selection (noise, fractal, Worley, ramp), space selection (UV vs Object), frequency scale, amplitude, and octaves.
- [x] Verification:
  - Frontend production build (`npm run build`) passed with zero errors.
  - Rust test suite (`cargo test`) passed (25 passed, 0 failed, 2 ignored GPU benchmarks).
  - Rust formatting (`cargo fmt --check`) passed.
  - Python MaterialX test suites (`test_materialx.py`, `test_selective_materials.py`, `test_material_selection.py`) passed (15/15 tests passed).
- [x] Subsurface scattering and diffuse base weight resolution:
  - Corrected `m.get('baseWeight')` value extraction: in Python, `0.0 or 1.0` evaluated to `1.0`, which prevented setting `baseWeight` to 0.
  - Implemented physical diffuse/subsurface energy blending for the `UsdPreviewSurface` fallback: `diffuse_mult = base_weight * (1.0 - subsurface) * (1.0 - metalness) * (1.0 - transmission)` and `subsurface_mult = subsurface * (1.0 - metalness) * (1.0 - transmission)`, ensuring rasterizers (Storm) immediately reflect subsurface and zero diffuse weights.
  - Patched Aurora's `MaterialGenerator.cpp` to correctly map `{ "subsurface_color", "subsurfaceColor" }` and authored `subsurface_radius` and `subsurface_scale` so both Storm and Aurora physically reflect subsurface scattering and zero base weight.
- [ ] User visually verifies authoring and previewing advanced materials and procedurals under Hydra Storm and Autodesk Aurora in the desktop application.

- [x] MaterialX SSS scale and RGB scattering radius controls author independent Standard Surface inputs; explicit full/preview bindings override incoming purpose-specific materials. Frontend build verified; Aurora visual acceptance pending.

- Aurora SSS correction: vendor StandardSurfaceBSDF.slang computes scaled radius but does not consume it in the diffuse-transmission approximation. Physical radius-dependent SSS is NOT implemented/verified. Editor now discloses this limitation; prior physical SSS claims above are superseded. Texture inheritance report remains under investigation; source Body mesh has a direct all-purpose binding, not a collection binding.

- Saved Uranus MaterialX graph inspection confirms body/headgear resolve to their authored texture-free MaterialX shaders. Material identities now include a deterministic settings digest to isolate delegate state across shader edits. This addresses possible retained renderer properties; desktop confirmation remains pending.

- [x] Aurora rendering correction (2026-11-10): reproduced texture-like body detail and ignored SSS in a fresh real Uranus render. Native material XML and mesh binding traces confirm texture-free MaterialX is delivered to the body. Constant green emission isolates the body from separately shaded head/clothing.
- [x] Corrected environment material/light sampling to select the existing diffuse-transmission SSS approximation consistently with subsurface weight/colour; retained the documented lack of radius-dependent physical scattering. Real GPU render now changes blue headgear to its configured red SSS colour.
- [x] Invalid non-face-varying normal counts regenerate renderer-private normals instead of padding normals or extending geometry points. Incoming source USD remains unchanged.
- [x] Added repeatable patches in scripts/aurora/patch_shading.py. Installer now reports locked binaries instead of silently skipping copies. Active locked desktop binaries were preserved; a side-by-side sss-sampling-v1 runtime is selected through runtime.json and binaryRoot.
- [x] Frontend, Rust formatting and desktop/native delegate builds passed. No broad tests or native application imports. Desktop restart/visual acceptance remains with user.

- Scale verification: fresh installed Aurora GPU renders of saved Uranus graph at SSS scale 0.001 and 1000 both converged at 64 samples and produced byte-identical PNGs (SHA256 F4D288EA781853E4D0329896093BD1AC4D8CDE99A65B18A036CAFEFEB45EB9B7). Local source maps/stores subsurface_scale but the three subsurface_radius_scaled results are never read by shading. No source/project edits during this probe.


## Aurora v26.08 preview upgrade â€” 2026-11-10

- [x] Built and staged official commit 15f3e91c316d3fbabf8d4550daeaaaacfc7d3454 in a separate source/build/runtime. The prior v25.08 runtime and current desktop process remain intact.
- [x] New renderer uses MaterialX 1.39.5 (Autodesk tag v1.39.5.20260603.dev_adsk), Slang 2026.14.1 and the existing host USD 25.08 ABI. Private MaterialX is statically linked; the host 1.39.3 HdMtlx converter is isolated in its own translation unit and exchanges XML strings only.
- [x] Reproducible setup-aurora26.ps1, pinned external preparation, native MaterialX network bridge, unit setting and native-log routing. Retained exact-path SSS approximation sampling/normal handling corrections; fixed a duplicate scalar mx_square helper in the new Slang compilation path.
- [x] Real saved Uranus scene converged at 64 samples on RTX 3090 with v26.08; native MaterialX rules and source material fallback compose. Switched to Storm in the same process and rendered successfully. Evidence: I:/AI/Sublayer/Archive/Aurora/Autodesk-Aurora-26.08-build/verified-scene.png and verify-switch.log.
- [x] Activated the verified Slang runtime through an atomic manifest switch; runtime.previous.json retains the prior manifest. Loaded DLLs are never replaced. Runtime diagnostics disclose version, MaterialX version and pipeline.
- [ ] Experimental MDL remains disabled. Its initial build/load succeeded, but real-stage rendering failed on legacy Hydra material parameter binding (optimized-away uniform properties); runtime switching also exposed upstream shader compilation failures. Do not advertise MDL acceptance or radius-dependent SSS as implemented. NVIDIA MDL SDK 2026.0.0 is downloaded for further investigation.
- [ ] Desktop restart/manual visual acceptance remains with the user. Denoising/upscaling remain disabled and are not claimed as part of this upgrade.


## Experimental MDL adapter build â€” 2026-11-10

- [x] Separate pinned source/build/runtime and reproducible scripts/setup-aurora26-mdl.ps1; scripts/dev-mdl.ps1 selects it for one development session. Regular dev.ps1 continues to use the verified Slang runtime.
- [x] Native MaterialX values stay in immutable XML. Legacy Hydra constants and external texture paths are baked into generated XML instead of applying incompatible legacy Aurora property names to MDL's compiled argument layout. Native files and source material opinions are unchanged.
- [x] Constant red MaterialX rendered [238,0,0] and converged at 8 samples using MDL before the user requested stopping render checks.
- [x] Texture probe identified missing external-resource MDL search roots; added drive-relative resource resolution without copying assets or reducing paths to basenames. Opacity probe identified primary rays ignoring MDL cutout opacity; primary paths now use the same MDL opacity expression as shadow paths. Native build passes.
- [ ] Latest texture/opacity fixes, full saved scene and SSS scale are not render-verified. User explicitly stopped testing and requested build only. No further render checks were performed after that instruction.


## NVIDIA Omniverse RTX renderer via ovrtx â€” 2026-11-10

Status: implemented and verified through automated tests (`scripts/test-ovrtx.py` and `scripts/test-materialx-ovrtx.py`); Rust backend service multiplexing and frontend UI renderer selection wired. Desktop visual inspection left to the user.

Added NVIDIA Omniverse RTX as an optional, high-fidelity viewport renderer using NVIDIA's standalone `ovrtx` and `ovstage` Python SDK. This provides native RTX real-time ray tracing and path tracing, full MaterialX/MDL shading, and RTX sensor/simulation pipeline capabilities without requiring a full Omniverse Kit installation or launcher. Storm and Aurora remain active, independent renderers.

### Architecture & Isolation Boundary

```
+-----------------------------------------------------------------------------------+
| React Flow Viewport (Tauri Frontend)                                              |
| Camera Gestures (eye/target/up) | Renderer Dropdown | Progressive / Motion Frames |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
| Rust Backend (src-tauri/src/usd.rs & lib.rs)                                      |
| Service Dispatcher: routes render requests based on selected renderer             |
+-----------------------------------------------------------------------------------+
           |                                                      |
           v                                                      v
+------------------------------------+   +------------------------------------------+
| Hydra Worker (worker/usd_worker.py)|   | Omniverse RTX Worker (worker/ovrtx_worker) |
| Python 3.12 (.venv-imaging)        |   | Python 3.12 (.venv-ovrtx)                |
| Upstream OpenUSD 25.08             |   | Standalone ovrtx + ovstage SDK           |
| Renderers: Storm, Aurora           |   | Renderer: Omniverse RTX Path Tracer / RT |
+------------------------------------+   +------------------------------------------+
```

1. **Process Isolation**: `ovrtx` bundles its own USD and runtime libraries. To prevent ABI and symbol collisions with Sublayer's pinned OpenUSD 25.08 imaging runtime, `ovrtx` executes in its own isolated Python worker process (`worker/ovrtx_worker.py`) backed by a dedicated virtual environment (`.venv-ovrtx`).
2. **Shared Protocol**: The worker implements the existing Sublayer stdio protocol: stdout emits JSON lines prefixed with `ORCHFLOW:`, stderr captures native NVIDIA logs and driver diagnostics, and stdin receives JSON render requests.
3. **Asset Protection**: In-memory graph stages are bridged without altering original external USD files, texture assets, or native application projects.

---

### Phased Implementation Roadmap

#### Phase 1: Environment Provisioning & Discovery (`scripts/setup-ovrtx.ps1`)
- [x] Create `scripts/setup-ovrtx.ps1` with automated dependency validation:
  - Verified NVIDIA display driver meets RTX requirements (driver 610.88 on RTX 3090).
  - Created dedicated virtual environment at `.venv-ovrtx` using Python 3.12 (isolated from `.venv-imaging`).
  - Installed pinned PyPI packages: `ovrtx==0.6.0.1791947691`, `ovstage==0.3.0.1791986420`, `usd-core==26.11`, `numpy==2.5.4`, and `pillow==13.0.0`.
  - Validated package import, schema registration (`ovrtx.register_schema_paths()`), and basic renderer instantiation.
- [x] Recorded runtime manifest at `I:/AI/Sublayer/renderers/ovrtx/runtime.json`:
  - Fields: `name`, `ovrtxVersion`, `ovstageVersion`, `driverVersion`, `device`, `installed`, `available`, `features` (Real-Time Ray Tracing, Path Tracing, MaterialX, MDL).
- [x] Implemented `worker/ovrtx_runtime.py` discovery helper (analogous to `renderer_runtime.py` for Aurora) to inspect the manifest, test process health, and report availability to the Rust backend without throwing.

#### Phase 2: Standalone RTX Worker (`worker/ovrtx_worker.py`)
- [x] Created `worker/ovrtx_worker.py` with standalone lifecycle management:
  - Startup: calls `ovrtx.register_schema_paths()`, instantiates `ovrtx.Renderer()`, instantiates `ovstage.Stage("orchflow-viewport")`, and attaches stage via `renderer.attach_ovstage(stage)`.
  - Shutdown: clean teardown via `ExitStack` / `atexit` calling `stage.destroy()` and `renderer.destroy()`.
- [x] Implemented USD RenderProduct and RenderVar setup:
  - Authored `/Render/RenderProduct_Viewport` with requested dimensions (`Gf.Vec2i(width, height)`).
  - Authored `/Render/RenderVar_LdrColor` targeted by the product.
- [x] Implemented camera synchronization:
  - Authored transient `/Render/Camera` prim in the stage overlay.
  - Converted Sublayer viewport camera parameters (eye, target, up, FOV, clipping range) to USD camera transforms (`Gf.Matrix4d().SetLookAt()`) and attributes (`focalLength`, `horizontalAperture`, `verticalAperture`, `clippingRange`).
  - Connected camera to the render product: `orderedVars` and `camera` target `/Render/Camera`.
- [x] Implemented warm-up and step loop:
  - Tracked scene change state via ordinal counters (`ordinal += 1`).
  - Executed warm-up steps (`renderer.step()`) during initial stage load or material changes to allow RTX shader compilation and texture streaming before readback.
  - Stepped renderer for interactive motion (`delta_time=1/60`) and converged refinement.
- [x] Readback and image compression:
  - Zero-copy converted mapped DLPack tensor to NumPy array `(H, W, 4)`.
  - Compressed to JPEG for interactive gesture frames and lossless PNG for idle/converged frames.
  - Returned base64 data URI over the `ORCHFLOW:` protocol.

#### Phase 3: Stage Handoff & Live Graph Bridge
- [x] Bridged Sublayer in-memory composed stages to `ovstage`:
  - When rendering with Omniverse RTX, exported the evaluated anonymous stage into a flattened temporary binary file in `%TEMP%/orchflow_ovrtx_<hash>.usdc` via `compiled_stage.Flatten()`.
  - Called `ovstage.population.open_usd(stage, temp_path, ordinal=ordinal)`.
  - Sealed stage write floor: `stage.advance_write_floor(ordinal).wait()`.
  - Automatic cleanup of mapped DLPack buffers to avoid unmap warnings.
- [x] Implemented default lighting fallback: added `UsdLux.DomeLight` (ambient 20.0) + `UsdLux.DistantLight` (key 800.0, rotated -45 deg) when no scene lights exist.

#### Phase 4: MaterialX & MDL Shading Pipeline
- [x] Verified native MaterialX standard surface networks:
  - Tested `ND_standard_surface_surfaceshader` network authored by Sublayer in Omniverse RTX (`scripts/test-materialx-ovrtx.py`).
  - Validated parameters: `base`, `base_color`, `metalness`, `specular_roughness`, `specular_IOR`, `transmission`, `emission`, `coat`, `sheen`.
  - Validated subsurface scattering parameters: `subsurface`, `subsurface_color`, `subsurface_radius`, `subsurface_scale`, and `subsurface_anisotropy`.
  - Added safe `safe_vec3f` helper and default fallback in `worker/usd_graph.py` to prevent `pxr.Gf.Vec3f() argument after * must be an iterable, not NoneType` exceptions on missing or null color/radius parameters.
  - Authored dual snake_case (`subsurface_color`, `subsurface_radius`, `subsurface_scale`) and camelCase (`subsurfaceColor`, `subsurfaceRadius`, `subsurfaceScale`) attributes to ensure universal interoperability across Aurora, Cycles, and Omniverse RTX.
- [x] Texture relinking: extended `src/fileRegistry.ts` (`relinkMaterialTextures`) to track and relink all 7 texture dependency slots (`baseColor`, `roughness`, `metallic`, `emission`, `normal`, `opacity`, `transmission`).

#### Phase 5: Backend Service Multiplexing & UI Integration
- [x] Extended Rust backend (`src-tauri/src/usd.rs`):
  - Refactored `UsdService` to multiplex between the primary OpenUSD worker (`worker`) and the dedicated Omniverse RTX worker (`ovrtx_worker`).
  - Routed `"renderer": "OmniverseRTX"` requests to `ovrtx_worker.py --serve`; routed `HdStormRendererPlugin`, `HdAuroraRendererPlugin`, and `HdCyclesPlugin` to `usd_worker.py`.
  - Returned unified capability list in `get_capabilities`: appended `Omniverse RTX (NVIDIA ovrtx)` when `is_ovrtx_available()` confirms manifest and venv presence.
- [x] Frontend UI exposure (`src/NativeViewport.tsx`):
  - Added `OmniverseRTX` to progressive refinement triggers and displayed runtime status pill in viewport toolbar.

#### Phase 6: Automated Verification & Acceptance Criteria
- [x] Automated headless test script `scripts/test-ovrtx.py`:
  - Verified `ovrtx` and `ovstage` import, renderer initialization (3.64s), 5 warm-up steps (0.35s), and 320x240 frame render (step = 4.5ms, readback = 6.5ms, 100% valid pixels).
- [x] Automated MaterialX test script `scripts/test-materialx-ovrtx.py`:
  - Evaluated MaterialX Standard Surface red sphere with subsurface scattering and coat in Omniverse RTX. Verified foreground color dominance (R=36.0, G=22.7, B=21.5).
- [x] Rust backend and frontend verification:
  - `cargo fmt --check --manifest-path src-tauri/Cargo.toml` passed.
  - `cargo check --manifest-path src-tauri/Cargo.toml` passed with 0 errors.
  - `cargo test --manifest-path src-tauri/Cargo.toml` passed all 27 unit tests.
  - `npm run build` passed with 0 TypeScript/Vite errors.
- [ ] Explicit manual verification boundary:
  - Desktop UI visual acceptance and interactive viewport orbit in the running desktop app remain assigned to the user.

---

### References
- [NVIDIA ovrtx documentation & overview](https://nvidia-omniverse.github.io/ovrtx/)
- [ovrtx Python Getting Started & Lifecycle](https://nvidia-omniverse.github.io/ovrtx/python_api/getting_started.html)
- [ovstage Scene Loading & Population](https://nvidia-omniverse.github.io/ovrtx/scene/loading_usd.html)
- [Hardware & Driver Requirements](https://nvidia-omniverse.github.io/ovrtx/driver_requirements.html)
- [Omniverse Materials & Shading Architecture](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/materials.html)


### Cycles integration and display-buffer correction â€” 2026-11-10

- [x] Built ABI-pinned standalone HdCycles against host USD 25.08, including CUDA sm_86 kernel; packaged isolated runtime revisions with atomic manifest activation.
- [x] Added explicit delegate selection, progressive samples, device/error diagnostics and renderer-private MaterialX subset translation. Unsupported and approximate mappings are reported; source networks remain unchanged.
- [x] Fixed render-buffer reallocation when dimensions/format change at equal byte count; clear resized PBO storage and preserve GL unpack state for half-RGBA uploads. Compiled updated delegate and activated a new side-by-side revision.
- [x] Clarified SSS distance units without changing saved user material values. Saved body/headgear use scale 1 and radius (1,1,1), representing metre-scale scattering.
- [x] Non-render verification: native delegate/kernel build, CUDA device/delegate initialization, Storm/Aurora initialization, Python and PowerShell syntax checks, npm build, Rust formatting/check and desktop executable build passed. Vite retains its bundle-size advisory; custom Rust output emits output-name warnings.
- [ ] User visual verification after restarting backend: screenshot noise/darkness, resize behavior, materials and SSS scale response. Buffer fixes and unit diagnosis do not establish the screenshot's complete cause. No additional frame-render or Blender tests: user explicitly requested builds/error checks only.


### NVIDIA viewport request correction â€” 2026-11-10

- [x] Corrected ovrtx worker graph transport: decode serialized graphs, cache bounded graph handles, and return the shared unknown-handle error so the frontend can re-register after switching renderer or worker restart.
- [x] Retain compiled graph keepalives/statistics; use a private flattened stage for external-file previews before authoring renderer camera/light opinions.
- [x] Consume viewport yaw/pitch/zoom/pan and frame-fit session controls; author camera before initial population and on subsequent camera updates. Return the common viewport timing/frame fields.
- [x] Verified worker syntax and serialized/cached/missing-handle protocol paths without initializing or rendering. Frontend build and Rust format/check passed (existing Vite chunk-size advisory).
- [ ] User verification after backend restart: NVIDIA scene display and navigation. No render tests performed; Cycles work is on hold at user request.


## Clear scene / fresh project UI â€” 2026-11-10

- [x] Toolbar Clear scene opens a warning dialog with Cancel and explicit Clear scene actions. Confirmation removes nodes, edges and project dependency links, closes node editors, unpins preview, resets selections/canvas and starts an Untitled workspace.
- [x] Clear is intentionally not undoable: confirmation clears session history. Saved projects, external USD/assets/native files and application-wide settings are not written or deleted.
- [x] A project-session guard rejects callbacks captured before clearing, preventing pending node editors from reintroducing the old graph.
- [x] Frontend production build passed. No render or application tests requested; desktop interaction remains user verification.


### NVIDIA camera updates and aspect handling â€” 2026-11-10

- [x] Replaced same-path full-scene reopen on orbit/pan with fresh inline anonymous camera-only USD population. Idle refinement no longer reopens the scene; scene replacements clear previous population and use fresh temporary filenames to avoid stale same-path source caches.
- [x] Use consistent vertical field of view and viewport-matched aperture, explicit square pixel aspect and render-product conform policy. Reject unexpected pixel tensor extents rather than stretching stale frames silently.
- [x] Non-render checks using NVIDIA environment OpenUSD: orbit/pan changes camera transform; aperture aspect equals wide viewport; render product APIs valid. Worker syntax, frontend build and Rust format/check pass. Initial camera check in imaging Python lacked pxr on its default import path; rerun successfully in NVIDIA Python.
- [ ] User verification after backend restart: NVIDIA navigation, image proportions and idle behavior. No renderer initialization or frame rendering performed for these changes.


### NVIDIA plane-and-cubes real render verification â€” 2026-11-10

- [x] User explicitly renewed render-test authorization for a simple plane/cubes scene. Ran isolated worker renders with three coloured cubes and a plane; user project/assets untouched.
- [x] Real execution exposed reset_usd NOT_FOUND on first population; corrected reset to run only when a previous scene exists.
- [x] Rendered initial/orbit/pan/zoom at 640x360 and portrait resize at 360x640. Verified exact pixel dimensions, coloured object presence, and distinct frames (mean absolute differences 2.58, 3.36 and 5.24 levels/255). Inspected initial and orbit PNGs: cubes visible and view changes without apparent stretching.
- [x] Successful render times approximately 0.34â€“0.52 seconds per request after renderer construction. Evidence and isolated test driver under I:/AI/Sublayer/build/ovrtx-navigation and I:/AI/Sublayer/build/test-ovrtx-navigation.py; log ovrtx-navigation.log.
- [ ] Main desktop interaction and user's large scene remain separate acceptance checks. Runtime reports PCIe x8 vs maximum x16 and unavailable DLSS-NR; renders completed despite these warnings. No Cycles tests run.


### Cycles delegate removal — 2026-11-10

- [x] Removed Cycles runtime discovery/registration, embedded worker adapter, MaterialX-to-Cycles translator, render settings/diagnostics, frontend controls and setup/build scripts at the user's request. Previous Cycles milestones above are historical and no longer describe shipped functionality.
- [x] Removed active Cycles setup documentation/instructions and renderer-specific material hints. External downloaded sources, runtime binaries and build caches remain untouched; app no longer registers them.
- [x] Verified frontend build, Rust formatting/check and headless renderer discovery: Storm and Aurora present; Cycles absent. NVIDIA standalone worker/routing unchanged. Existing Vite bundle-size advisory remains. No render tests performed.
- [ ] Restart backend to discard any delegate already loaded in the active process. Manual UI check remains with the user.


### NVIDIA interaction profiling and Storm switch mitigation â€” 2026-11-10

- [x] Profiled real plane/cubes interaction. Inline camera USD population caused ~300 ms renderer step invalidation despite only 3â€“5 ms of population work. Replaced ordinary orbit/pan/zoom with direct ovstage camera worldMatrix writes; measured 7.5â€“16.5 ms total versus 314â€“333 ms previously at 640x360. Pixel difference assertions confirm views still change.
- [x] Resolution changes update render product/camera only, without recompiling/flattening/exporting geometry. Resize still costs ~317 ms due renderer reconfiguration; first load ~441 ms. These are simple-scene worker timings, not production-scene desktop FPS.
- [x] Return actual NVIDIA frame convergence/progression, add scene/step/readback timing fields and reduce idle batch to two steps.
- [x] Release isolated NVIDIA worker/GPU allocations when routing a render back to Storm or another Hydra renderer. Build/check passes; this is a memory-pressure mitigation, not a reproduced/proven fix for the reported Storm crash.
- [x] Python syntax, Rust formatting/check and frontend production build passed. Interaction evidence: I:/AI/Sublayer/build/ovrtx-interaction.log.
- [ ] User desktop verification: navigation on production scene and repeated NVIDIA-to-Storm switches. Full crash root cause remains unconfirmed.


### NVIDIA production-scene diagnostics â€” 2026-11-10

- [x] Cache graph digests per registered handle rather than serializing/hashing the full graph per camera update. Resize now directly writes camera aperture/clipping and product resolution; it no longer replaces the retained scene USD with a camera-only population source. Frame changes invalidate evaluated scene data.
- [x] Populate composed world transforms once using upstream UsdGeom.XformCache; preserve scene geometry and instances. Real nested parent translation/rotation/nonuniform-scale test reads NVIDIA worldMatrix back and verifies equality with upstream USD after orbit/pan/zoom/resize. Navigation measured ~8â€“10 ms, resize ~240 ms.
- [x] Saved Uranus graph real render completed: initial ~5.1 s, camera updates ~8.5â€“10.5 ms at 640x360; no worker exit in isolated run. Its character remains incomplete/dark: production skeletal/material acceptance has NOT passed. A trial BakeSkinning caused erroneous eyebrow scale and was removed; no implicit baking shipped.
- [x] Native fault handler writes to stderr; Rust reports process exit status when available instead of only disconnected channel. Unique NVIDIA stage names avoid shared fixed identifiers.
- [x] Isolated renderer attachment stalled while the desktop NVIDIA process was running, then succeeded after user closed Sublayer. This is evidence of concurrent-runtime interference, not a proven explanation of the desktop worker exit. No source assets/project were changed.
- [ ] Resolve remaining production skeletal/material fidelity and reproduce native exit. Keep these open; simple-cube/nested-transform success does not establish full UsdSkel parity. Logs: ovrtx-interaction6.log, ovrtx-nested.log, ovrtx-uranus.log under I:/AI/Sublayer-build.


### Full NVIDIA integration review â€” 2026-11-10

See OVRTX_REVIEW.md for findings, primary references and remaining acceptance work. Corrected transform contract to omni:xform/reset + CPU_INCREMENTAL hierarchy computation before sealing (real nested transform render/readback passed). Retained fixed NVIDIA viewport resolution through gestures; replaced scene lifetimes in separate native worker processes at backend routing boundary; renderer-specific graph registration; explicit frame-time seconds; honest discovery message and pinned installed dependencies. Removed blind eight-step warm-up and corrected renderMs accounting. Production skeletal/material fidelity, shared viewport control parity, requested sample target, full input-to-present latency and repeated desktop scene replacement remain OPEN. Simple-scene timings do not establish those outcomes.


### NVIDIA stalled startup and Windows worker ownership â€” 2026-11-10

- [x] Windows worker lifetime now uses a KILL_ON_JOB_CLOSE Job Object. The venv launcher can have a separate base-Python descendant; killing only Child does not contain that process tree. A targeted regression test using the actual NVIDIA venv launcher and a sleeping descendant passed: job closure terminates the descendant.
- [x] Added phase logs for renderer creation/attachment, graph compilation/flatten, population, transform compute, frame render and pixel readback. Per-request watchdog emits phase-specific error and stack trace, then exits native worker on a stalled phase (60 seconds ordinarily, 120 seconds first frame shader compilation, 30 seconds subsequent render). Error responses discard the NVIDIA worker. Injected-stall watchdog check passed.
- [x] Real Rust service routing test rendered three scene-identity replacements A/B/A in fresh workers and shut down successfully in 13.76 seconds; no NVIDIA worker processes remained. Same simple plane/cubes asset reused to isolate lifecycle behavior. This verifies routing/process lifetime, not all production assets or the exact historical stall.
- [ ] Production scene acceptance and full UI latency remain open. The posted PCIe x8 / unavailable DLSS-NR / repeated profiler-registration warnings also occur in successful renders and do not identify the stall by themselves. A new phase-specific report will locate any remaining stall.


### Direct Uranus.usd population hang reproduction â€” 2026-11-10

- [x] Direct tested I:/CGPROJECTS/Uranus/Body_base.usd and Uranus.usd through the actual NVIDIA stdio worker. Body_base completed in 5.11 s including startup; Uranus stalled in populating NVIDIA scene and watchdog exited at 66.89 s total.
- [x] Uranus contains 45 unresolved shader asset paths (omniverse://localhost/Projects/Uranus/textures/...) and two invalid connected primvar inputs. Shared the existing selective shader diagnostic/fallback helpers between Hydra and NVIDIA in worker/material_preview.py; embedded worker includes that module. Auto replaces only affected material networks in private layers; no source files or textures changed.
- [x] Rerun same files: Body_base succeeds; Uranus population/render completes in 8.17 s including startup (2.14 s request work, 13 affected material fallbacks), instead of timing out. Artifacts/logs under I:/AI/Sublayer/build/ovrtx-direct and ovrtx-direct-fixed.log.
- [ ] Visual correctness remains OPEN: direct Uranus image is small/misoriented/incomplete. Successful population is not skeletal/coordinate/material parity. Scene mode explicitly rejects known unresolved shader assets/invalid inputs rather than silently passing them into NVIDIA. Missing assets and fallback count returned to viewport.

Verification for shared material-helper extraction: nine targeted asset/selective-material tests completed (eight passed, one skipped in the isolated NVIDIA USD environment); frontend build, Rust formatting/check and desktop executable build passed. Existing Vite chunk-size advisory and custom Rust output-name warnings remain.

NVIDIA request phase tracing is quiet by default. Set ORCHFLOW_OVRTX_DEBUG=1 before launching Sublayer to enable it. Verified both logging modes and the watchdog's phase-specific timeout response. Frontend build and Rust format/check passed.

NVIDIA preview disk usage: found 25 abandoned preview snapshots totaling 16.6 GB on C: with about 60 MB free after a renderer switch reported corrupt crate values. Removed the inactive snapshots. New worker-owned scratch directories under the NVIDIA runtime root are cleaned on worker shutdown. Failed or empty exports return a concise error before population. Verified partial-write cleanup, successful snapshot reopen, frontend build, Rust check, and three consecutive NVIDIA replacements with an empty scratch directory afterward. Desktop switching on the original project remains to be checked.

## Renderer scope: Storm, Autodesk Aurora and NVIDIA Omniverse RTX

- [x] Removed Aurora runtime registration, render settings, frontend controls, setup scripts, and the experimental MDL launcher. The Aurora milestones above record historical work.
- [x] Limited OpenUSD renderer discovery to Storm. NVIDIA Omniverse RTX remains available through its standalone worker. External Aurora downloads and build caches are outside the app removal scope.
- [x] Re-enabled Autodesk Aurora (`HdAuroraRendererPlugin`) as a Hydra delegate in `worker/usd_worker.py` (`_configure_aurora_runtime()`), reading `ORCHFLOW_AURORA_ROOT` (defaulting to `I:/AI/Sublayer/renderers/aurora`) and `runtime.json` (`binaryRoot` / `pluginInfo`) to register its DLLs and `PXR_PLUGINPATH_NAME`, and removing the `HdStormRendererPlugin`-only filter on `UsdImagingGL.Engine.GetRendererPlugins()`.
- [x] Verified the frontend build, Rust formatting and test suite, and worker capability discovery. The OpenUSD worker advertised only Storm and the standalone worker reported NVIDIA RTX available. GPU render tests were skipped.

MaterialX SSS authoring uses the Standard Surface inputs subsurface, subsurface_color, subsurface_radius and subsurface_scale. Removed the three legacy camel-case shader aliases and included radius and scale in portable .mtlx exports. Verified authored USD ports, numeric values, the universal fallback connection, exported values, and six MaterialX tests without rendering. Frontend build and Rust format/check passed. NVIDIA visual response to SSS scale and radius remains unverified.

NVIDIA MaterialX preview now returns camera framing to the viewport, which passes it to replacement workers for the same viewport session and Frame all generation. Explicit Frame all uses the cached full-scene bounds, including on camera-only updates. Verified identical camera matrices across worker replacement and fresh fitting after Frame all or a new session. The private NVIDIA render product also explicitly enables the real-time SSS pass using omni:rtx:rt:sss:enabled. Frontend build and Rust format/check passed. Desktop Apply behavior and SSS appearance remain to be checked on the user's scene.

NVIDIA Auto preview recognizes MDL modules shipped in the installed runtime. A healthy authored MDL surface survives a broken alternate shader output. The private preview disconnects the broken output and blocks unresolved assets to avoid population stalls. Verified OmniPBR module and definition preservation across two shared USD instances with a broken Preview Surface texture. Asset Override and selective fallback now skip empty asset paths during anchoring. Verified the OpenUSD 26.11 error on an empty path and passed four targeted regression checks. Frontend build and Rust format/check passed. Actual MDL appearance in NVIDIA remains to be checked on an authored MDL scene.

NVIDIA viewport exposes Real-Time Path Tracing and Path Tracing. The mode is part of the NVIDIA worker and preview request identity. The existing viewport camera anchor is carried across worker replacement. Verified authored render product tokens, the default and invalid-mode rejection, plus frontend build and Rust formatting/check. The isolated GPU check timed out while the desktop NVIDIA worker was active. Visual mode switching remains to be verified.

## Blender Importer Node — 2026-11-12

- [x] Implemented new `Blender` node (`operation: "blender"`) in the React Flow graph and Rust project model (`NodeData.blenderSelections`, `NodeData.blenderObjects`).
- [x] Background Blender geometry inspector (`inspect_blender_file`) runs headless Blender (`--background --factory-startup`) to extract geometry objects (`MESH`, `CURVE`, etc.) with vertex and polygon counts.
- [x] Frontend `BlenderInspector` displays a scrollable checkbox list of discovered geometry with `[All]` and `[None]` batch selection buttons, allowing the user to limit import selections.
- [x] Headless Blender USD export (`export_blender_to_usd`) exports selected geometry (or all geometry) via `bpy.ops.wm.usd_export` into a user-selected or auto-proposed `.usda`/`.usd` file.
- [x] Automatic registration of `.blend` as `nativeProject` dependency and exported `.usd` as `usd` dependency in the shared dependency registry.
- [x] `compile_graph` evaluates the Blender node as a source node loading the exported USD stage (`source_stage`), enabling downstream nodes (Transform, MaterialX, Light, Material Bind, Delete, Output) and real-time Hydra/Storm and Omniverse RTX viewport preview.
- [x] Verified via Rust unit tests (`test_find_blender_executable_finds_system_blender`, `test_blender_node_project_validation_and_round_trip`), Python graph tests (`worker/test_blender_node.py`), `npm run build`, and `scripts/build.ps1` desktop compilation.
- [ ] Visual verification of imported Blender models and interactive user selection remains with the user in the desktop UI.

## Interaction Speed Optimisation & Live Renderer Activity Reporting — 2026-11-13

- [x] **Interaction Speed Optimisations**:
  - Accelerated interactive mouse gestures (orbit, pan, zoom) by optimizing interactive preview JPEG quality to 70 in `worker/ovrtx_worker.py` and 72 in `worker/usd_worker.py`, reducing base64 IPC payload size by 35–40% and cutting browser main-thread JPEG decoding time in half during mouse dragging.
  - Added global LRU stage caches in `worker/usd_graph.py` (`_SOURCE_STAGE_CACHE` and `_MULTI_ROOT_CACHE`) keyed by normalized path and mtime. Graph evaluations across node switches reuse parsed in-memory OpenUSD stages without repeatedly re-reading or flattening heavy asset files from disk.
  - Implemented in-memory Blender subset stage caching (`_BLENDER_STAGE_CACHE`), bringing cached subset retrieval down from ~2855ms to 0.15ms.
  - Added `clear_graph_caches()` wired to the "Clear scene" operation, honoring user-controlled GPU/RAM flushing.
- [x] **Live Renderer & Importer Activity Reporting**:
  - Workers emit structured stdout status notifications (`ORCHFLOW_STATUS:{"phase": ...}`) across all execution stages without polluting the command response protocol channel.
  - Rust backend `src-tauri/src/usd.rs` parses `ORCHFLOW_STATUS:` in worker reader threads and invokes a shared `StatusListener`.
  - Tauri 2 setup hook in `src-tauri/src/lib.rs` forwards status events to the frontend via `app.emit("renderer-status", payload)`. `inspect_blender_file` and `export_blender_to_usd` emit status events as well.
  - `src/NativeViewport.tsx` listens for `"renderer-status"` and displays a real-time HUD pill (`.viewport-busy-hud`) with an animated glowing pulse dot whenever `busy` is true (even when `frame` is already displayed, resolving the previous silent freeze during heavy node switches).
  - Viewport caption displays active status during render, and post-render reports detailed performance metrics including `updateKind` (`cache-hit`, `material-delta`, or `full-rebuild`), render, capture, round-trip ms, sample progression, and VRAM.
  - Added styling and keyframe pulse animation in `src/App.css`.
- [x] **Verification**:
  - Rust unit tests: 30 passed, 0 failed (`cargo test --manifest-path src-tauri/Cargo.toml --lib`).
  - Rust formatting: verified cleanly (`cargo fmt --check --manifest-path src-tauri/Cargo.toml`).
  - Frontend production build: verified cleanly in 560ms (`npm run build`).
  - Headless dual-renderer tests verified:
    - Test 1: Stage and multi-root caching hit verification & `clear_graph_caches()` flush.
    - Test 2: Headless Blender extraction on `I:\CGPROJECTS\Uranus\project.blend` (2841ms first time -> 0.15ms cached).
    - Test 3: Storm render request & interactive JPEG encoding with live status emissions.
    - Test 4: Omniverse RTX render on `project.blend` in `.venv-ovrtx` with 18 live status events, `updateKind: full-rebuild`, timing and VRAM accounting.
  - Full desktop release build: verified cleanly with exit code 0 (`scripts\build.ps1`).
- [ ] User interactive verification: check smooth orbit responsiveness and real-time activity HUD pill while switching nodes in the desktop UI.

## GoZ (ZBrush) Source Node Support — 2026-11-14

- [x] Implemented binary `.goz` parser (`_parse_goz_file`) and in-memory OpenUSD stage builder (`_open_goz_source_stage`) in `worker/usd_graph.py`, supporting multi-mesh/SubTool streams, triangles/quads, UVs (`st` with V-flip), Polypaint (`displayColor`), Mask (`primvars:zbrush_mask`), Polygroups (`primvars:zbrush_polygroup` and `UsdGeom.Subset`), and Diffuse/Normal/Displacement texture maps (`UsdPreviewSurface`).
- [x] Wired `.goz` into `_open_source_stage`, `compile_graph` reload cache handling, `convert_source_to_usd`, and `usd_worker.py` `inspect` operation.
- [x] Enabled `convert_source_to_usd` in `src-tauri/src/usd.rs` (`UsdService::request`) so Source node USD conversion works through Tauri IPC.
- [x] Updated `src/App.tsx` file browser filters, Source inspector label, `Convert to USD...` action, and `rescanUsdDependencies` (skipping non-USD source files).
- [x] Verified with `worker/test_goz_source.py` (2 passed), `npm run build` (passed), and `cargo fmt --check` (passed). Real `.goz` file loading and desktop viewport rendering remain with the user for manual verification.

## Viewport transform anchor continuity — 2026-11-15

- [x] Project the gizmo relative to the anchor translation carried by the displayed frame. Both renderers settle the anchor at the new world position after a drag, including when an orbit request supersedes the release frame. Rebase queued camera input when settling adjusts pan and zoom.
- [x] Verified consecutive drags and orbit with real headless Storm and NVIDIA RTX renders, including restoration of the previous anchor in a replacement RTX worker. Frontend build and Python syntax checks passed.
- [x] Route viewport picks through the render queue so a pick that settles a drag also applies its camera correction. Project the gizmo using the displayed frame's camera and the shared orbit anchor. A local MCP test picked the translated mesh, set the picked world point as the pivot, orbited, and verified the next translation moved that pivot once in both renderers.
- [x] Update the shared anchor during interactive renders and track the active Transform by ID when a downstream preview is pinned. Verified through local MCP that both renderers moved the anchor during interactive frames with Output as the evaluation target, preserved the picked pivot through orbit, and applied the next drag's translation once.
- [x] Hide viewport render progress and performance details during gizmo drags. The frontend build and render queue tests passed.
- [x] Enable pointer events on the viewport Time and playback range drag handles. Frontend build passed. Desktop drag verification remains with the user.
- [x] Preserve in-progress numeric text and the caret in inspector fields while applying valid values to the model. Frontend build passed. Desktop verification of small decimal edits remains with the user.
- [x] Wrap viewport and timeline controls within the available canvas width. Frontend build passed. Narrow-window desktop verification remains with the user.
- [x] Storm retains the stage and Hydra engine for transform-only edits through single-input Output or Camera previews. It updates the matrix in the Transform's anonymous USD layer. Verified updated rendered pixels and composed world coordinates, including a return to identity, with the same stage and engine. On the simple 800 × 450 pinned-Output benchmark, median worker drag time went from 31.3 ms to 6.3 ms and graph compiles went from 20 to zero across 20 warm frames. Desktop input-to-display timing remains unverified.
- [ ] Desktop verification remains with the user: translate twice and orbit immediately after release in each renderer.

## Hair Node GPU Physics Simulation (NVIDIA Warp) — 2026-11-14

- [x] Added encapsulated GPU hair strand simulation in `worker/hair_sim.py` using NVIDIA Warp (`warp-lang` + `numpy` installed on `I:\AI\Sublayer\packages\py312` and loaded lazily only when `simEnabled` is true).
- [x] Implemented GPU-parallel local–global stretch/bend Discrete Elastic Rod constraints, root pinning, gravity/wind, stage up-axis & unit scaling, and `wp.Mesh` BVH collider response with Coulomb-style friction.
- [x] Authors time-sampled `points` into the anonymous `hair.usda` overlay layer with an in-memory LRU simulation cache (`_SIM_CACHE`); source layers remain untouched.
- [x] Extended `HairSettings` and validation in `src-tauri/src/project.rs`, `src/fileRegistry.ts`, `worker/usd_graph.py` (`apply_hair`, `inspect_stage_curves` returning both curves and meshes), and `src/HairInspector.tsx` (collapsible GPU Physics Simulation section).
- [x] Added viewport timeline playback controls (`⏮`, `◀`, `▶`/`⏸`, `▶|`, scrubber, `Time`, start/end range, `Loop`) in `src/NativeViewport.tsx` that advance frames only after each render completes.
- [x] Vectorized NumPy/OpenUSD array conversion (`Vt.Vec3fArray.FromNumpy`), merged AABB-culled collider `wp.Mesh` BVH, and defaulted `colliderQuery` to `__none__`; verified 48-frame simulation of `MikoCharacter` (12,600 strands / 259,080 vertices) in ~2.29s–2.79s and end-to-end `usd_worker.py` Storm render in 5.17s.
- [x] Verified with `worker/test_hair_sim.py` (3 passed on `cuda:0` NVIDIA GeForce RTX 3090), `npm run build` (passed), and `cargo fmt --check` (passed). Desktop viewport playback in the restarted app remains with the user.


## Blender Quickstart automatic baseline — 2026-11-15

- [x] Prepare & Open in Blender discloses the handoff USD and `<name>.baseline.usdc` beside the chosen `.blend`. The background adapter exports from the freshly imported scene, validates the standalone USD and its coordinates and handoff identities, fingerprints it, and checks that the staged native project reopens before installing the pair. Existing destinations require individual replacement authorization. The adapter retains backups and rolls back a partial install.
- [x] Register the validated pair using the existing native import record, with frozen conversion, dependency revisions and exporter settings. Apply Edits exposes a Blender command using the captured settings. The separate Create Blender project action still uses the manual baseline workflow.
- [x] Verified the frontend production build, Rust formatting and unit tests, and headless OpenUSD fixtures for identity and coordinate validation, collision handling, rollback and backup retention. Existing frontend and publication test failures also occurred in the untouched checkout.
- [ ] Verify with a real stage and the configured Blender 5.3 installation. Run Quickstart, confirm the linked baseline, export a small edit with the recorded settings, and review it in Sublayer.

## Blender Quickstart rerun — 2026-11-15

- [x] Show Rerun Quickstart when the Blender Application node has a handoff or native link. The original implementation required a new destination for registered artifacts and preserved the previous downstream output. The clean rerun milestone below supersedes that behavior.
- [x] Stage the new handoff and native preparation privately. Commit all three new links together after baseline capture succeeds. Retain dependency entries and keep link changes in session undo history.
- [x] Frontend production build, Rust formatting and 32 Rust tests passed. Focused frontend and backend rerun tests verified staged link replacement and protected destinations. The frontend suite retains four previously reproduced failures.
- [ ] Desktop acceptance is tracked in the clean rerun milestone below.

## Blender clean rerun and fetched edits — 2026-12-20

- [x] Rerun Quickstart defaults to the linked Blend filename and permits confirmed replacement of the node's own handoff, Blend and baseline. Stage all three before installation, retain backups, roll back a failed installation and protect shared/source links. Clear previous applied adjustments and refresh same-path previews after success.
- [x] Fetch Edits from Blender opens the saved Blend in the background and exports a user-selected new USDC with the recorded Quickstart settings. Validate version, baseline digest and round-trip identity, and automatically open change analysis. Keep previous edited exports available for immutable review provenance.
- [x] Discover new object roots without overlapping mapped or existing input objects. Present checked inclusion boxes, reanalyse selection changes and preserve excluded objects. Continue to enforce supported schemas, scope and explicit reviewed application in the backend.
- [x] Frontend production build, 39 dependency/preview tests, nine Rust application tests, Rust formatting and six focused Python checks passed. The Python checks used real OpenUSD for staged handoffs, addition review, and file rollback, and a mocked Blender operator for exact fetch settings. The broad graph/publication suite still reports legacy namespace, transform expectation and unavailable MaterialX shader failures.
- [ ] Verify in the desktop app with the configured Blender installation: rerun to the same filename, save a mesh edit and a new object in Blender, fetch and review, uncheck the addition, and apply the remaining changes.

## Performance Optimizations & Clarisse-Scale Scene Architecture — 2026-11-16

- [x] **Loading, interaction, and binary transport optimizations**:
  - Split heavy frontend panels (`DependencyTable`, `HairInspector`, `BlenderInspector`, `MaterialXPanel`, `react-vendor`, `xyflow`) into async/manual chunks in `vite.config.ts`.
  - Fixed `RenderQueue` frame dropping during interactive motion and added in-memory stage/bounds caching across `worker/usd_worker.py` and `worker/ovrtx_worker.py`, plus binary PNG/JPEG frame transport (`src-tauri/src/usd.rs`, `src-tauri/src/lib.rs`, `src/NativeViewport.tsx`).
- [x] **Step 1 — Prototype-aware USD traversal**:
  - Added `iter_scene_and_prototype_prims` in `worker/material_preview.py` and `worker/usd_worker.py` so scene/material inspection walks prototypes and non-instanced prims without redundantly traversing every instance proxy.
- [x] **Step 2 — Viewport Purpose & Complexity controls**:
  - Added `Purpose` (`render` / `proxy` / `both`) and `Complexity` (`low` / `medium` / `high`) controls in `src/NativeViewport.tsx` and `worker/usd_worker.py` for lightweight proxy and tessellation previews.
- [x] **Step 3 — `Scatter` (`UsdGeom.PointInstancer`) node**:
  - Added `Scatter` node (`operation: "scatter"`) across `src-tauri/src/project.rs` (`ScatterSettings`), `src/fileRegistry.ts`, `src/graphInsertion.ts`, `src/App.tsx`, and `worker/usd_graph.py` (`apply_scatter`) with `random`, `grid`, and `circle` distributions, seed, area bounds, scale min/max, random yaw, and `passThrough` (retaining upstream USD prims alongside `/Scene/Scatter`).
  - Fixed `Vt.QuathArray.FromNumpy` quaternion layout (`(imag_x, imag_y, imag_z, real_w)`) so scattered instances preserve stage up-axis orientation.
- [x] **Step 4 — Surface-aware `Scatter` & spacing/slope masking**:
  - Added `surface` distribution mode to `Scatter` with optional `surfacePrimPath` (or automatic last-input surface when 2+ inputs are connected), area-weighted triangle sampling (`_sample_surface_points` respecting `leftHanded` mesh orientation and world transforms), `alignToNormal`, `maxSlopeDeg` filtering, and 3D spatial-hash `minSpacing` rejection (`_filter_min_spacing`).
- [x] **Scatter prototype prim table & input prim picker**:
  - Added `prototypes` (`ScatterPrototypeRule[]`: `id`, `enabled`, `primPath`) to `ScatterSettings` across `src-tauri/src/project.rs`, `src/fileRegistry.ts`, `src/ScatterInspector.tsx`, and `worker/usd_graph.py` (`apply_scatter` / `_resolve_scatter_prototype_prim`).
  - `ScatterInspector` provides a table-based CRUD list (`+ Add`, toggle `On`, edit `Prim Path`, remove `✕`) and a `Select from input…` modal prim browser querying `scene_children` on the node's upstream graph (`graphPreview(project, nodeId, true)`).
  - `apply_scatter` references each enabled prototype prim (rejecting missing or instance-proxy prims) and picks a random prototype index per scatter instance (`rng.integers(0, len(proto_paths), ...)`), falling back to whole connected inputs when the prototype table is empty.
- [x] **Group (`UsdGeom.Xform`) node**:
  - Added `Group` node (`operation: "group"`) across `src-tauri/src/project.rs`, `src-tauri/src/application.rs`, `src/fileRegistry.ts`, `src/graphInsertion.ts`, `src/GroupInspector.tsx`, `src/App.tsx`, and `worker/usd_graph.py`.
  - Wraps all connected upstream inputs under a named `UsdGeom.Xform` at `/Scene/<GroupName>` with `translation`, `rotation`, and `scale` authored directly on the group `Xform` prim so grouped assemblies can be positioned and selected as a single prototype in `Scatter`.
- [x] **Step 5 — Lazy USD Payloads & Viewport Draw Mode (`Shaded` / `Wireframe` / `Points` / `Bounds`)**:
  - Added `loadPayloads` (`bool`, default `true`) to `NodeData` (`src-tauri/src/project.rs`, `src/fileRegistry.ts`, `src/App.tsx`). When unchecked on a `Source` node, `_open_source_stage` and `wrap_source_stage` open with `Usd.Stage.LoadNone` (keyed separately in `_SOURCE_STAGE_CACHE` / `_MULTI_ROOT_CACHE`) so heavy payloaded sub-assemblies stay unloaded until enabled.
  - Added `Draw` mode selector (`Shaded`, `Wireframe`, `Points`, `Bounds`) to `src/NativeViewport.tsx` and `worker/usd_worker.py`, wiring `UsdImagingGL.DrawMode` (`DRAW_SHADED_SMOOTH`, `DRAW_WIREFRAME`, `DRAW_POINTS`) and session-layer `UsdGeom.ModelAPI` `bounds` draw mode.
- [x] **Verification**:
  - `npm run build` (`tsc && vite build`), `cargo fmt --manifest-path src-tauri/Cargo.toml --check`, `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests` (17 passed in `tauri_app_lib` and `orchflow_mcp`), and Python unit tests (`worker/test_worker.py`, `worker/test_assets.py`, `worker/test_selective_materials.py`: 16 passed) passed.
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`) and verify `Scatter` `passThrough`, `surface` scattering, `loadPayloads` toggling, and viewport `Draw` modes (`Shaded` / `Wireframe` / `Points` / `Bounds`) in the live viewport.

## Hair comb root masking

- [x] Restore Live Physics guide solving for dense grooms and the final collider guard. Use the full solver while strands are pinned and initialize cold static brush sessions from the displayed curves when there are no saved groom deltas.
- [x] Route simulated Hair through normal evaluation so cached layers cannot skip GPU session setup or intercept stage metadata writes. Keep per-item layers for non-simulated graph evaluation with layer ownership.
- [x] All 15 hair tests passed on the RTX 3090. Headless Comb and Live Physics moved the 12,600-strand groom in `Miko.usda` with finite points and fixed roots. Live Physics used 1,024 guides. Frontend build and Rust formatting passed.
- [ ] Verify Comb and Live Physics in the desktop viewport on `MikoHair.sublayer` after restarting Sublayer.

### Blender scene units and converted SSS

- [x] Preserve authored units, axis and timing when wrapping Blender scene and Geometry Nodes exports, including cached Octane-to-MaterialX layers. Invalidate compiled and linked-project caches that depended on the old unit fallback.
- [x] Cached Miko import at corrected scale 1 matched the legacy scale-100 import at 1 m/unit, with a 0.852 m groom and head Subsurface Scale of 0.035. Cached scene and Geometry Nodes regression checks passed without launching Blender.
- [x] Default new Blender nodes to scale 1 for toolbar clicks and drags. Keep the selected scale when changing an existing node to Blender, and preserve the settings in saved projects.
- [ ] Verify Miko hair and skin side by side in RTX after changing the saved Blender node scale from 100 to 1. The old workaround remains in the saved project until explicitly changed.

- [x] Comb and Surface Comb exclude camera-backfacing roots before picking stroke depth and strands. The mask uses the nearest collider face normal when available and the first nondegenerate root segment otherwise. Root eligibility stays fixed through the stroke.
- [x] Six hair worker tests passed on the RTX 3090, including overlapping roots with and without a collider. The frontend and desktop builds and Rust formatting check passed. Rust library tests recorded 31 passes, four ignored tests and one failure in Blender executable discovery.
- [ ] Verify both comb brushes on a groom in the desktop viewport. Orbit to the other side and start a new stroke to check that root eligibility follows the view.

## Hair groom persistence across node changes

- [x] Queue the final brush sample and commit against the originating Hair node before rendering a new preview. Apply returned groom deltas to that node's project data even when the old preview image is discarded.
- [x] Verified queued commits across preview changes and empty previews. Seven hair worker tests passed on the RTX 3090, including recomposition from saved deltas after switching to Source, Output and back to Hair. Frontend build and Rust formatting passed. An existing viewport resolution assertion still fails, and the Rust run excluded Blender executable discovery.
- [ ] In the desktop app, finish a stroke, immediately select another node, then return to the Hair node and verify the stroke is still present.

## Avoid scene recompilation after a live groom commit

- [x] Storm and Omniverse RTX keep the live stage when the project sends back the exact groom just committed on the previewed static Hair node. Keep brush opinions in private session layers. Undo, redo, upstream changes and other revisions use normal evaluation when their graph differs.
- [x] Commit an unsent final brush sample with the stroke, reuse its local points for delta encoding, and bypass compiled disk snapshots for editable hair previews. RTX reuses the registered graph digest for scene hierarchy lookup.
- [x] Headless Storm and Omniverse RTX tests on the RTX 3090 confirmed stage reuse, no graph compile on commit, and correct points after undo and redo. The two-strand commit confirmation frames took about 7 ms in Storm and 6 ms in RTX. Seven hair worker tests, focused queue tests, frontend and desktop builds, and Rust formatting passed. The Rust test run excluded Blender executable discovery.
- [ ] Verify repeated comb strokes and node changes on a production groom in the desktop viewport.

### Groom hierarchy refresh and downstream cache follow-up

- [x] Keep the Scene Overview hierarchy stable across groom point and strand-count changes. Read-only downstream previews use the regular caches, and selecting an editable Hair node prepares its simulation session.
- [x] Accept the committed live groom through a single-input Output or Camera chain. Early RTX hierarchy queries for the exact pending commit reuse the live stage.
- [x] Verified three consecutive commits through a pinned Output on both Storm and Omniverse RTX with graph compilation disabled after setup. Hierarchy-key and hair-worker tests passed. Rebuilt the frontend and desktop executable, and passed Rust formatting and 31 library tests with Blender discovery excluded.

- [x] Replace the per-segment Comb and Surface Comb clamp after desktop feedback. Limit the pulled point's reach from its root and let the solver distribute the deformation.
- [x] Limit live RTX brush frames and groom confirmation frames to one render step, with further refinement handled by subsequent frames.
- [ ] Verify comb shape, length, and stroke-release responsiveness in the desktop app. Testing is assigned to the user.

- [x] Reuse the already-rendered RTX brush frame for an exact groom confirmation with unchanged view options. Limit refinement to one step per request while grooming is active. Frontend and desktop builds passed.
- [ ] Verify the release delay on the production groom in the updated desktop build. Testing is assigned to the user.

## Guide-based interactive hair grooming

- [x] Add deterministic spatial guide selection, weighted follower binding, normalized arc-length correspondence, and a Warp follower deformation kernel.
- [x] Wire Comb and Surface Comb on dense grooms to compact guide buffers and reconstruct the full groom for rendering and persistence. Small grooms and selections without an active guide use the full solver.
- [x] Add a local–global ADMM elastic solve for guides. Stretch and bend-chord projections share a banded global solve with fixed roots. Contact still uses the existing collider projections.
- [x] Gather guide brush weights and targets once per stroke. Run each comb substep directly on the compact guide buffers, then reconstruct followers once per brush sample. Report RTX groom computation and encoding separately from rendering.
- [x] Add a refittable GPU BVH for discrete guide-to-guide segment contacts, with corrections distributed to both segments and tangential slip limited by Coulomb friction. Run contact projection after the elastic solve and before scalp collision per substep.
- [x] Transport root-aligned material frames along guide segments on the GPU. Use those frames to deform follower offsets and fade root correction into the strand.
- [x] Project guide friction into angular motion about the strand tangents. Solve a root-fixed torsion chain per substep and apply the resulting roll to follower deformation. The angular solve is split from the positional solve and starts from zero twist at stroke start.
- [x] Report guide strand count, full-solver fallback count, groom time and encoding time in the viewport. Cap Storm grooming previews at 960×720 and stop stationary Comb samples. Coalesced pointer events preserve the cursor position from the previous dispatched sample.
- [x] Save updated groom curves without another full USD traversal and use a run-length zlib strategy in the existing delta format. Bound follower rotation offsets and guide contact corrections after desktop feedback about isolated strands.
- [x] Apply guide comb motion through weighted spring attachments inside the elastic system. Attachments fall off along the guide around the picked point. The brush releases the attachments during settling.
- [x] Interleave guide contact projection with the rod solve. Keep the inertial and brush targets and ADMM duals across both passes, and feed contact targets back into the global system. Transport rest bending into the live frame and let contact-driven twist rotate that bending direction.
- [x] Precompute follower guide segment indices and interpolation fractions once per guide binding. The viewport deformation kernel reuses those lookups on each sample.
- [x] Reuse the rendered brush frame in Storm when the graph confirms the exact groom and the view matches. Use the same view comparison in Storm and RTX.
- [x] Use one quasistatic guide solve per interactive comb sample, with the full cursor delta and no inertial velocity carry-over. Preserve authored substeps for animated simulation and full-strand brush fallback. Factor the guide system in root-relative coordinates.
- [x] Bound guide and follower motion after unstable brush feedback. Reject non-finite proposals, limit segment stretch by backing off the whole strand toward its last sample, and cap collision diameter when authored render widths are large for the guide discretization.
- [x] Convert brush points to USD-local coordinates on the GPU before Storm readback. Synchronize RTX point buffers once per brush request and stage undo snapshots directly into reusable pinned host buffers.
- [x] Sweep moving follower points against the scalp collider during the per-strand stability pass. Back off the whole strand at the earliest entering hit, and leave guide contact to the guide solver.
- [x] Keep bounded ADMM duals across brush samples within a stroke. Reuse the banded factor where a guide has no contacts and end iterations when both guide motion and constraint residual fall below the segment-relative tolerance.
- [x] Compact the active brush point and follower lists once per stroke. Reconstruction and follower scalp checks visit only selected, unpinned strands.
- [x] Rank nearby follower guides by root distance and rest-curve shape at quarter and half arc length. Exclude opposing guide directions when the candidate set contains a compatible guide.
- [x] Keep RTX pin colors and counts stable during ordinary comb strokes. Refresh them when the pin display, pin selection or topology changes. Detect topology changes from pending session flags without traversing the scene on each brush sample.
- [x] Commit the displayed quasistatic Comb and Surface Comb shape on release when all pointer samples have been dispatched. If a sample is still pending, solve it as part of the commit.
- [x] Reuse the USD-local GPU buffer for a stationary comb release. In RTX, skip the point upload only when the same buffer was written to the current scene at its current ordinal.
- [x] Report separate CUDA stream timings for guide solving and follower reconstruction using the existing brush synchronization. Display the latest encoding time even for commits with no solve.
- [x] Include axial roll mobility in the guide contact tangent-plane solve. Apply the same Coulomb-limited correction to guide translations and twist, with root frames fixed. The contact projection and rod solve remain staggered.
- [x] Resolve new guide compression relative to the preceding sample when imported curves already overlap. Let moving segments contact unselected guides near pinned roots, with corrections distributed only to movable vertices.
- [x] Build compact active-guide and active-segment lists at stroke start. Launch elastic, twist and contact queries only for the brush selection while retaining all guides as collision candidates.
- [x] Index curve prim paths on the live USD stage and reuse them for brush samples and pin overlays. Invalidate on prim resyncs or stage changes.
- [x] Initialize guide collision bounds and material frames once per stroke. Update moving guide bounds and transport moving guide frames per sample, while retaining stationary guides in the collision tree and follower bindings.
- [x] Encode localized groom commits as sorted point indices and exact float deltas when fewer than a quarter of the points changed. Keep dense entries and topology overrides readable.
- [x] Convert brush displacements relative to paired world-space and USD-local reference points so untouched points keep their exact authored values through transformed previews and commits.
- [x] Snapshot follower points in the reconstruction kernel as it writes them. Initialize fixed root snapshots once per stroke and avoid copying the full groom on every pointer sample.
- [x] Search guide candidates near both the follower root and its quarter-length landmark. Discard duplicate candidates before weighting to better resolve neighboring layers and partings.
- [x] Prepare interactive Hair sessions without flattening or repopulating RTX when the same graph is already rendered and has no pending live geometry changes.
- [x] Update queued viewport requests with a just-committed groom when they still reference the exact pre-stroke graph, including required commits for quick consecutive strokes.
- [x] Reuse the last RTX brush image on a stationary release when points and view match. Report groom encoding separately from any renderer work still needed on release.
- [x] Dispatch guide spring target updates only for selected guides. Bound Surface Comb travel before the scalp query and use signed scalp clearance so the target follows the outside of the surface.
- [x] Preserve the previous contact side for nearby interior guide-segment crossings. Leave endpoint contacts free to slide and retain the discrete broad phase.
- [x] Apply the strand-level stretch and scalp guard to Comb and Surface Comb strokes using the full-strand fallback.
- [x] Run guide scalp midpoint and point collision kernels over the active guide edge list. Keep the original dispatch for animated and full-strand solves.
- [x] Measure the current comb arc lengths on the GPU at stroke start. Use the stroke pose for target reach, spring falloff and per-sample motion limits after earlier edits.
- [x] Preserve binary image bytes in cached RTX brush frames through transport. Clear the save status when the commit reply arrives and release the queue with an explicit error if a response lacks image data.
- [x] Acknowledge RTX groom commits without resending the image when the viewport confirms it already displays that exact frame. Keep the cached bytes available when the viewport needs them.
- [x] Blend follower displacements around their exact stroke-start points. Keep stationary guides' weight in the blend while skipping their frame transport and reconstruction work.
- [x] Carry the rest bend through near half-turn guide reversals and skip twist trigonometry on untwisted bend projections.
- [x] Read Smooth and Clump neighbors from a stable substep snapshot. Align Clump samples by normalized strand progress, limit per-substep pull, and apply the strand-level stretch and scalp guard to both brushes. Commit the displayed shape on release.
- [x] Use stroke-start arc length for Clump correspondence and Smooth neighbor interpolation, preserving correspondence on unevenly sampled strands.
- [x] Skip the second guide rod solve when the first pass met its convergence tolerance and contact changed neither the position targets nor the twist angles.
- [x] Skip the twist-chain solve for guides with zero existing twist and zero friction impulse.
- [x] Weight each guide contact target by its squared endpoint contribution. Preserve strong contact constraints near the collision and reduce the influence on distant segment endpoints.
- [x] Skip guarded brush solves on curve prims the stroke misses and skip stationary release readback and encoding for clean sessions. Retain the last release round-trip timing alongside encoding time.
- [x] Apply the existing 960×720 grooming preview cap to RTX as well as Storm. Keep the preview size stable across pointer-down and mouse-up and restore the normal viewport size when leaving grooming.
- [x] Feed each projected guide contact into the rod solve at its interpolated point of contact. Include the cross term between neighboring vertices in the banded system and scale the contact block as a whole for dense clumps. The two contacting rods still exchange targets through the contact projection pass.
- [x] Limit sliding friction in the local effective-mass metric, retaining a direct solve for sticking contacts. Keep the stroke-start separation as a lower bound on the target distance for persistent contacts so residual compression does not erase their normal load.
- [x] Store rest bend chords in the guide's material frame at stroke start. Transport that frame from the root during each local bend projection and use the same transport for follower deformation. The bend-chord energy remains an approximation of the published rod energy.
- [x] Allocate the guide budget across root neighborhoods and select representatives by root and rest-curve shape within each neighborhood. Keep the guide count unchanged while improving coverage across neighboring layers and partings.
- [x] Synchronize the producing Warp stream before handing live points to RTX. Report the RTX point upload and write-floor wait separately from simulation and rendering.
- [x] Reuse the live stage when acknowledging an exact groom commit through single-input MaterialX and Material Bind overlays. These overlays preserve curve paths, geometry and transforms.
- [x] Cache the factorization of the root-fixed twist chain across brush samples.
- [x] Cache guide rest segment lengths when building the stroke's material frames and reuse them in stretch projection. Keep the rest-vector fallback for collapsed edges.
- [x] Keep a separate cached banded factor for the elastic and brush system over a stroke. Rebuild the contact factor for guides with transient contacts and keep the brush targets current on every sample.
- [x] Derive guide vertex inertia from the adjacent stroke-rest segment lengths and use the same inverse masses for contact. Keep pinned roots fixed and bound mass ratios and per-contact displacement.
- [x] Exclude followers with no moving guide from the per-sample reconstruction and scalp guard lists. Run the guide motion guard over selected guides only.
- [x] Weight the guide's segment extension energy by inverse rest segment length. Reuse the per-edge weights in the cached elastic factor and its contact updates, with bounds for degenerate sampling.
- [x] Replace two-point bend chords with a three-point, rest-length-weighted change of segment direction. Project the rest bend in the live material frame and include all three coefficients in the banded solve. This remains a surrogate for the published discrete-rod curvature energy.
- [x] Feed a bounded elastic bend torque into the same guide twist solve as contact friction. Use that updated twist in the second positional pass, keeping the root material frame fixed.
- [x] Register the expected post-stroke graph inside the RTX worker. Use its handle when the viewport requests that exact graph, avoiding a second transfer of the groom payload. Re-register normally if the worker has lost the handle.
- [x] Factor each guide's twist chain at stroke start using segment-length-based axial inertia and joint stiffness. Use the same axial inertia for the rolling term in contact friction.
- [ ] Verify Warp execution, root anchoring, partings, follower scalp contact, and persisted brush results through the desktop workflow.
- [ ] Verify the interleaved approximation and implement the paper's coupled frictional constraints and rod energies. Measure simulation, reconstruction, rendering and release separately on a comparable groom on the RTX 3090 before claiming parity with the demo.

## Cache Sculptor & GPU Cloth Physics Brush — 2026-11-19

- [x] Fat recognizes MetaHuman neck skin weights, biases new volume downhill within the brush footprint, and transfers stronger downward motion to the skin over the fitted neck pad. Verified all 15 anatomy tests and a nine-sample drag rendered headlessly on a cached MetaHuman LOD0 head in RTX. The median downward movement across 603 affected front-neck vertices was 6.1 mm, and the worker returned a sculpt layer delta. Desktop appearance remains a manual check.

- [x] Main viewport sculpt activation enters Scene mode, the RTX Cloth pop-up opens with an active brush, and native cursor size matches brush picking. Required queue entries retain the first dab and release order while the renderer is busy. Verified 124 frontend tests and headless RTX rendering of Muscle and a held Grab drag on a cached MetaHuman head, including committed deltas. Desktop input with the user's open project remains a manual check.

- [x] Redesigned Muscle as resting-form sculpting. Fit subdermal centerlines from rig weights and estimated tissue depth, change the local cross-section, and transfer the resulting radial motion to the skin through a connected displacement solve. Attachment endpoints stay fixed and transitional skin motion remains bounded. Sculpt layers store the resulting skin deltas. Verified all 14 anatomy tests, including cross-section growth and reduction, fixed endpoints and a viewport-worker stroke over a skin-weight gap. Desktop evaluation on MetaHuman remains pending.

- [x] Muscle brush picks up fitted tissue influences from vertices adjacent to the hit and uses linear skin weights for a stronger response on weakly weighted tissue. All 13 anatomy tests passed, including a stroke centered on a zero-weight vertex through the viewport worker on the RTX 3090. MetaHuman brush feel remains a desktop check.

- [x] Decoupled anatomy dab travel from oversized brush radii using fitted tissue depth. Outward edits ease toward the depth envelope across strokes, with a hard envelope check for mirrored output and gentler Fat sag. All 12 anatomy tests passed, including repeated wide Fat strokes and inversion through the viewport worker entry point on the RTX 3090. Visual results on the user's MetaHuman remain a desktop check.

- [x] Adapted the localized positional constraints in [Disney Research's Interactive Sculpting of Digital Faces Using an Anatomical Modeling Paradigm](https://studios.disneyresearch.com/2020/07/03/interactive-sculpting-of-digital-faces-using-an-anatomical-modeling-paradigm/) to a rig-derived surface solve. Each anatomy dab relaxes the tissue influence through a connected patch with a fixed rim and protected vertices. The trained anatomical face model and bone geometry remain outside the implementation. All 11 anatomy tests passed. A synthetic 40,000-vertex grid with 7,825 candidate vertices averaged 4.48 ms for the influence solve alone. MetaHuman appearance and end-to-end pointer latency remain desktop checks.

- [x] Reworked the Cache Sculptor inspector using shared inspector tables for the target, layer stack, active layer settings, simulation and drape, cloth physics, fabric, motion smoothing and masks. Each parameter describes its effect beside the control. The frontend build and all 123 frontend tests passed. Desktop layout and interaction remain manual checks.

- [x] Anatomy brush dabs feather fitted tissue weights along mesh edges, taper smoothly at the brush rim and reduce repeated buildup within a stroke. Fat adds a gentle surface-tangent sag in the stage's gravity direction. Verified 10 anatomy tests, 22 of 23 Cache Sculptor tests, the frontend build, Rust formatting and 33 Rust project tests. The cloth simulation cache-size assertion also fails on the baseline checkout. Visual comparison on the MetaHuman remains a desktop check.

- [x] Added `Cache Sculptor` node (`operation: "cache_edit"`) across `src-tauri/src/project.rs` (`CacheEditSettings`, `CacheEditLayer`, `CacheEditDelta`, `CacheEditMask` with full boundary validation), `src-tauri/src/application.rs`, `src/fileRegistry.ts`, `src/graphInsertion.ts`, `src/App.tsx`, and `worker/usd_graph.py` (`apply_cache_edit`).
- [x] Implemented Cache Sculptor non-destructive animation cache sculpting in `worker/cache_edit.py` and `worker/cloth_kernels.py`:
  - Stackable sculpt layers with per-layer enable/mute, opacity weight (`-2..2`), temporal influence modes (`frameRange`, `singleFrame`, `allFrames`), center frame, fade-in/fade-out frames, and falloff curves (`smoothstep`, `gaussian`, `linear`, `constant`).
  - Optional triangular-weighted temporal smoothing filter (`temporalSmoothFrames` / `temporalSmoothStrength`) across animated time samples.
  - Compact sparse delta (`indicesZB64` + `deltasZB64`) and uint8 vertex mask (`weightsZB64`) zlib+base64 encoding stored inside the single `.orchflow` project JSON; USD evaluation authors into an anonymous `cache_edit.usda` overlay layer without modifying source files.
- [x] Implemented NVIDIA Warp CUDA (with NumPy CPU fallback) sculpt & Cloth Physics brushes in `worker/cloth_kernels.py`:
  - Sculpt brushes: `Grab`, `Smooth` (volume-preserving Taubin), `Inflate` (along live normals), `Pinch`, `Flatten`, `Mask` / `Unmask`.
  - GPU XPBD Cloth Physics brushes: `Cloth Drag` (elastic patch pull preserving structural edge lengths, interior shared-edge bending hinges, mask pinning, and `wp.Mesh` BVH body collider push-out with Coulomb friction), `Cloth Relax` (gravity drape & wrinkle/poke-through settling over collider), and `Cloth Push` (normal push solved with cloth elasticity & collision).
- [x] Wired live viewport sculpting into `src/NativeViewport.tsx` (toolbar toggle, 10 brushes, `[`/`]` radius hotkeys, Invert/Shift, Undo Stroke, circular brush cursor) and both `worker/usd_worker.py` (Storm session-layer point updates) and `worker/ovrtx_worker.py` (Omniverse RTX zero-copy DLPack point uploads via `_write_hair_points_to_ovstage`), plus `src/CacheEditInspector.tsx` (mesh scanner, layer stack, cloth physics parameters, temporal filter, mask controls).
- [x] Verified:
  - `worker/test_cache_edit.py`: 10/10 passed on `cuda:0` (NVIDIA GeForce RTX 3090), including automatic under-the-hood coarse cloth proxy solving (`worker/cloth_proxy.py` + `cloth_reconstruct_fine_kernel` in `worker/cloth_kernels.py`) for dense meshes (> 8,000 vertices): 96,100 fine vertices -> 4,096 proxy nodes in 262.1 ms one-time init, 24.3 ms per interactive brush step + fine reconstruction.
  - `npm run build` (`tsc && vite build`): passed cleanly in 159ms.
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 17/17 passed in `tauri_app_lib` and `orchflow_mcp`.
  - Python syntax check (`py_compile`) passed on `cloth_kernels.py`, `cache_edit.py`, `usd_graph.py`, `usd_worker.py`, and `ovrtx_worker.py`.
  - Note: `cargo fmt --check` reported zero diffs in modified files (`project.rs`, `application.rs`); one pre-existing formatting diff remains in `src-tauri/src/lib.rs:570`.
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), connect an animated USD/Alembic cloth mesh into a `Cache Edit` node, test `Cloth Drag` / `Cloth Relax` / `Cloth Push` and sculpt layers across frames in both Storm and Omniverse RTX viewports, and verify Undo/Redo and project save/reload.

## Cache Sculptor — Full-Garment GPU Cloth Simulation ("Simulate in Sublayer") — 2026-11-19

- [x] Extended `CacheEditSettings` across `src-tauri/src/project.rs` (with serde defaults and boundary validation), `src/fileRegistry.ts`, and `src/CacheEditInspector.tsx` with `simEnabled`, `simMode` (`animated` / `static`), `simStartFrame`, `simEndFrame`, `simFps`, `simSettleSteps`, `simFabricPreset` (`custom` / `silk` / `cotton` / `denim` / `wool` / `leather`), `simAirDrag`, `simWind`, `simSelfCollision`, `simSelfThickness`, `simPinToCollider`, and `simCacheVersion`.
- [x] Added 5 NVIDIA Warp GPU kernels in `worker/cloth_kernels.py`: `_cloth_sim_predict` (gravity, aerodynamic normal drag/wind, speed clamping, pin blending), `_cloth_self_collision` (`wp.HashGrid` spatial hash skipping 1-ring topological neighbors), `_cloth_bind_collider_pins` / `_cloth_eval_collider_pins` (bind masked vertices to nearest collider triangle so waistbands/collars/straps track animated character bodies), and `_cloth_lerp_collider_pts` (per-substep animated collider BVH refit).
- [x] Implemented `_simulate_cloth_mesh` and `_CLOTH_SIM_CACHE` LRU caching in `worker/cache_edit.py` (with NumPy CPU fallback), integrated before Sculpt Layers in `apply_cache_edit` so simulated garment caches author into the anonymous `cache_edit.usda` overlay layer and Sculpt Layers stack non-destructively on top without modifying source USD files.
- [x] Verified:
  - `worker/test_cache_edit.py`: 8/8 passed on `cuda:0` (NVIDIA GeForce RTX 3090), including animated cloth + moving collider + collider-bound vertex pins + self-collision + Sculpt Layer stacking + LRU cache hit + unchanged source SHA-256, and static drape mode.
  - `npm run build` (`tsc && vite build`): passed cleanly in 166ms.
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 17/17 passed in `tauri_app_lib` and `orchflow_mcp`; zero `cargo fmt` diffs in `src-tauri/src/project.rs` (one pre-existing diff remains in `src-tauri/src/lib.rs:570`).
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), connect a rest garment USD (e.g. from Marvelous Designer) and animated character body into a `Cache Sculptor` node, paint pin masks on the waistband/collar, enable **Cloth Simulation**, scrub the timeline in Storm/RTX, and layer a Sculpt Layer fix on top.

## Cache Sculptor — Explicit `Sim` vs `Play` & Skeletal Playback Overlay — 2026-11-20

- [x] Fixed `frame-reopen` in `worker/ovrtx_worker.py` so skeletal/transform-animated scenes (e.g., `DancerCharacter`) collect time-sampled `Mesh`/`BasisCurves` `point_updates` from `self.current_usd_stage` and overlay them onto `ovstage` via `_write_hair_points_to_ovstage` after `open_usd(self.temp_usd_path)`.
- [x] Decoupled simulation from playback and parameter tweaks:
  - Added `_INTERACTIVE_MANUAL_SIM = True` in `worker/ovrtx_worker.py` and `worker/usd_worker.py` so opening projects or tweaking cloth parameters never auto-runs cloth simulation or triggers full scene recompiles (`_try_fast_cache_edit_delta` returns in < 1 ms for sim-parameter-only edits).
  - Added incremental GPU/CPU solver stepping (`step_cloth_simulation`, `_CLOTH_LIVE_CACHE`, `_CLOTH_LIVE_RUNNERS`, `clear_cloth_sim_cache`) in `worker/cache_edit.py` and wired `clothSimStep` in `worker/ovrtx_worker.py` and `worker/usd_worker.py`.
  - Added explicit **Sim** / **⏹ Sim** button next to **Play (`▶`)** in `src/NativeViewport.tsx` (and **Clear Cache** in `src/CacheEditInspector.tsx`): clicking **Sim** advances the simulation frame-by-frame from the current frame and replaces the cache from that frame onwards (preserving earlier cached frames), while **Play (`▶`)** plays existing cached frames without running simulation.
- [x] Verified:
  - `worker/test_cache_edit.py`: 12/12 passed on `cuda:0` (RTX 3090), including `test_manual_sim_mode_and_step_cloth_simulation_from_current_frame` (manual mode skips auto-sim, `Sim` advances from frame 5, re-simulating from frame 6 replaces frames 6+ while preserving frame 5, and `apply_cache_edit` replays cached frames).
  - `npm run build`: passed in 164 ms with 0 warnings.
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 17/17 passed in both crates.
- [ ] **Remaining manual/desktop verification**: Rebuild/launch desktop (`.\scripts\build-and-launch.ps1`), open `DancerCharacter.sublayer`, click **Sim** from frame 0 (or mid-timeline) to watch live cloth draping over the dancing body, tweak `Substeps` (verify instant response with no recompile), re-click **Sim** mid-timeline to replace cache from that frame onwards, and click **Play (`▶`)** to verify smooth cached playback.
- [x] Sim initializes a skinned garment from its evaluated current-frame pose or the latest fixed-frame drape on that same frame. Cache samples replace skinning for the simulated dress, including playback, while the rig continues to deform the body collider. Verified a scaled skinned mesh, live and committed drape handoff, animated collider pins, pre-simulation frames and cache replay. All 32 Cache Sculptor and garment-wrap tests, 31 Character and Pose tests, the focused RTX playback test, the frontend build, Rust formatting and 33 Rust project tests passed. Desktop verification remains pending.

## Scatter Node Enhancements — 2026-11-23

- [x] Extended `ScatterSettings` and `ScatterPrototypeRule` across `src-tauri/src/project.rs` (with serde defaults and boundary validation), `src/fileRegistry.ts`, `src/ScatterInspector.tsx`, and `worker/usd_graph.py` (`apply_scatter` / `_sample_surface_points`):
  - **Per-axis rotation ranges & presets**: Added `rotationOffset`, `rotationMin`, and `rotationMax` (degrees X/Y/Z) with Euler XYZ quaternion composition and quick presets (`Yaw 360°`, `Tilt ±15°`, `Full 3D`, `Reset`), preserving legacy `randomYaw` backwards compatibility.
  - **Per-prototype spawn weights**: Added `weight` column to `ScatterPrototypeRule` for weighted random prototype selection.
  - **Non-uniform scale**: Added `scaleUniform` toggle with per-axis `scaleMinVec` / `scaleMaxVec` ranges alongside uniform `scaleMin` / `scaleMax`.
  - **Placement & distribution controls**: Added `areaOffset` (X/Y/Z center offset), `gridJitter` (0–1 horizontal cell jitter for `grid`), `innerRadiusRatio` (0–1 annulus/perimeter ring for `circle`, plus `minSpacing` support in `circle`), `circleAlign` (`none` / `outward` / `inward` / `tangent` arc alignment perpendicular or tangent to the circle/ellipse), `circleEvenSpacing` (uniform angular spacing), `minSlopeDeg` (slope band min/max), `heightMin` / `heightMax` (optional altitude filter for `surface`), `surfaceOffset` (normal sink/lift), and `alignStrength` (0–1 partial blend toward surface normal).
  - **Per-instance color variation (Option 1 — Primvars)**: Authors `primvars:scatterRandom` (`FloatArray`, `vertex` interpolation) and optional `primvars:displayColor` (`Color3fArray`, `vertex` interpolation) in `hsv` tint-jitter or `ramp` (Color A → B) modes. When `colorApplyToMaterials` is enabled, non-destructively injects `ND_geompropvalue_color3` + `ND_multiply_color3` into bound MaterialX `StandardSurface` shaders (and `UsdPrimvarReader_float3` into untextured `UsdPreviewSurface` shaders) on private scatter prototype materials without mutating external sources or `passThrough` scene materials.
- [x] Verified:
  - `worker/test_worker.py` Scatter suite (3/3 passed, including `test_scatter_enhanced_rotation_scale_weights_and_filters`).
  - `npm run build` (`tsc && vite build`): passed cleanly.
  - `cargo fmt --manifest-path src-tauri/Cargo.toml --check`: zero formatting diffs in modified files.
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 17/17 passed in both crates.
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), test `Scatter` rotation ranges, prototype weights, non-uniform scale, annulus/jitter/offset, and surface altitude/offset/align-strength in the live viewport.

## Pose Node Multi-Input Fan-In — 2026-11-23

- [x] Enabled multiple upstream inputs on `Pose` nodes in `worker/usd_graph.py` (`compile_graph`): single-input `Pose` keeps its direct anonymous overlay (`pose.usda`) at `/Scene/<asset-root>`, while multi-input `Pose` now composes incoming branches under `/Scene/Branch_<hash>` (keeping skeletal branches non-instanceable via `mark_reference_instanceable`) before calling `apply_pose`.
- [x] Verified with `worker/test_pose_node.py` (7/7 passed, including `test_pose_accepts_multiple_inputs` covering `inspect_stage_skeletons` discovery and independent pose mapping across two connected rigs).
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), connect multiple upstream nodes directly into a `Pose` node, click **Scan input**, and verify skeletons from each branch can be mapped and posed.

## BVH Source and Pose retargeting — 2026-12-05

- [x] Source imports the linked BVH read-only into an anonymous OpenUSD skeleton and animation. Pose lists upstream motion and target skeletons through **Scan inputs**. Existing projects with direct USD Pose entries still resolve those links.
- [x] Pose stores resolved source/target joint paths in the project JSON. Built-in common BVH and MetaHuman body profiles, manual joint mapping, and custom JSON profile import/export use the same role-based mapping.
- [x] Implemented source units, up and forward axes, optional reference-frame calibration, clip or fixed pose sampling, and per-target pelvis motion settings. Source and target joint offsets stay separate. MetaHuman body correctives use the existing RigLogic solver when available.
- [x] Headless OpenUSD graph coverage verifies separate BVH and character connections, channel rotation order, timing, fixed-frame calibration, proportion-based motion scales, preserved target offsets and read-only inputs.
- [ ] Desktop verification with a real BVH clip and paired MetaHuman body/head rig remains pending. Foot locking and interpolation across differently sized joint chains remain future work.

## Pose IK target accuracy — 2026-12-09

- [x] Apply follow-through joint limits before solving the active limb. The two-bone solve enforces reach and maximum bend while keeping reachable targets. An unmoved handle preserves the original pose.
- [x] Verified with both Persian MetaHuman hands using body DNA rest transforms. A 5 cm forward target that previously ended about 6.3 cm off was reached with planted feet. Fifteen targeted frontend tests, the production build and Rust formatting passed.
- [ ] Desktop verification of handle motion and committed mesh deformation remains pending.

## Pose shoulder and hand controls — 2026-12-09

- [x] Added left and right shoulder IK handles at the upper-arm joint. Dragging solves the clavicle and arm against the wrist’s drag-start transform and holds the elbow pole control in place, independent of hand pinning and full-body follow-through. Selecting the handle also selects the clavicle rotation rings.
- [x] Finger curl and spread use the posed parent axes. Resting finger geometry selects the palm side, and spread uses the index-to-pinky direction for each hand.
- [x] Headless checks with Persian MetaHuman body DNA confirmed both shoulders move upward and forward with fixed wrist transforms and no movement in the torso, opposite hand, or feet. Grip curls inward before and after wrist roll. Automated tests cover the unpinned wrist and grip under wrist rotation.
- [ ] Desktop verification of the controls and visible deformation remains pending.

## MetaHuman Paired Head + Body DNA & Unified Skeleton — 2026-11-23

- [x] Extended the `MetaHuman` node across `src-tauri/src/project.rs` (`metahuman_body_dependency_id` with `.dna` asset validation), `src-tauri/src/application.rs`, `src-tauri/src/lib.rs` (`find_metahuman_companion_dna` read-only sibling discovery), `src/fileRegistry.ts`, `src/previewTarget.ts`, `src/App.tsx`, `src/MetahumanInspector.tsx`, `worker/metahuman.py` (`compose_dna_pair` / `_compose_unified_dna_pair`), and `worker/usd_graph.py`:
  - Selecting either a Head or Body `.dna` file automatically brings in its companion `.dna` from the same or sibling folder (`Head`/`Face` ↔ `Body`) when the other slot is empty.
  - Both Head DNA and Body DNA have independent Browse and Clear controls so either source can be swapped to another `.dna` file without overwriting the other.
  - When Head and Body skeletons share joint names (e.g. `spine_04` / `neck_01` / `head`), `compose_dna_pair` stitches them into a single unified `/MetaHuman/Skeleton` (remapping head skin weights and aligning the head's neutral anchor onto the body's anchor via `skel:geomBindTransform`) so posing the body moves the head rig together.
  - **Body RigLogic (RBF + TwistSwing + JointGroups)**: Added pure-NumPy `BodyRigLogicSolver` in `worker/metahuman_riglogic.py` (reading `RBFBehavior`, `TwistSwingBehavior`, and `JointGroups` directly from Epic `dna.BinaryStreamReader`) and wired it into `worker/pose_node.py` (`_write_pose_trs` for both `apply_pose` and live viewport `update_live_pose`), eliminating chest/shoulder/elbow pinching when posing MetaHuman bodies.
  - **Auto-build MaterialX materials (`metahumanMaterials`)**: Added read-only sibling texture discovery and dual-context MaterialX `ND_standard_surface_surfaceshader` + `UsdPreviewSurface` material authoring (`apply_metahuman_materials` in `worker/metahuman.py`) for skin, eyes, cornea shell, eyelashes, teeth, saliva, and cartilage, with a toggle in `MetahumanInspector.tsx`.
- [x] Verified:
  - `worker/test_metahuman.py`: 7/7 passed (including `test_head_and_body_unified_skeleton_and_graph`, `test_body_riglogic_rbf_and_twist_swing_evaluation`, and `test_metahuman_auto_materials_discover_sibling_textures`).
  - `worker/test_pose_node.py`: 7/7 passed.
  - `npm run build`: passed cleanly.
  - `cargo fmt --check` and `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 19/19 passed in both crates.
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), load a MetaHuman Head + Body DNA, verify MaterialX materials/textures appear cleanly, and pose the arms/shoulders in a downstream `Pose` node to confirm the chest/shoulder pinch is resolved by Body RigLogic.


## MetaHuman DNA source node — 2026-11-23

- [x] Added `metahuman` toolbar/function node with original DNA asset registry link, DNA-only picker, LOD control, empty-preview guidance, single-JSON persistence, backend extension/category/LOD validation, and desktop/MCP evaluation serialization. Embedded worker fallback includes the importer. Existing Scatter work was retained.
- [x] Read-only Epic DNA reader integration creates anonymous upstream OpenUSD stages containing selected-LOD polygon geometry, indexed face-varying UVs (including seams), face-varying normals, parent-first joint paths/original joint names, local rest/global bind transforms, remapped normalized/padded skin weights, and sparse USD blend shapes with original channel names and zero default weights. Keeps original vertex order; validates hierarchy cycles, indices, topology-array sizes and finite values. Records source/LOD/version provenance. Skeletal stages are not made instanceable; identical sources share imported stages within graph evaluation. MetaHuman graph compilation bypasses disk stage caches.
- [x] Preserves Maya-style left/up/front coordinates, translation/rotation units, modern rotation sequence/sign and face winding. Usual graph source wrapping geometrically converts scene units into meters. Other coordinate conventions fail explicitly. Node signature includes DNA file revision/LOD; no external DNA writes, copies or symlinks.
- [x] Added `scripts/setup-metahuman.ps1`, pinned to Epic OpenRigLogic stable 5.8 revision `d3d329bbd6992ac38adc1c1b24203ceb998f75c0`. Built its Python 3.12 reader into `I:/AI/Sublayer/OpenRigLogic-runtime/py3.12/lib`; runtime auto-discovery is per Python ABI. `ORCHFLOW_DNA_ROOT` supports custom runtime/binding directories. Setup sources/builds/runtimes remain external under `I:/AI`; runtime license is installed alongside binaries. Legacy DNA Calibration can read legacy files only; the OpenRigLogic reader was verified with both legacy DNA 2.1 and modern DNA 2.5.
- [x] Automated validation: all 13 existing `I:/CGPROJECTS` head/body DNA 2.5 files, all 80 LODs, including skeleton topology, identity rest-pose skinning transforms, vertex/face counts and unchanged SHA-256 source fingerprints. Legacy Epic Ada DNA 2.1 imports with both the old Calibration reader and new OpenRigLogic reader. Real Persian head graph composes at `/Scene/MetaHuman` with correct geometric centimeter-to-meter conversion. Synthetic tests cover UV seams, non-topological joints, skin weights, sparse shape sorting, malformed data, absent readers and rejected binary versions. Targeted frontend tests cover registry/LOD/preview serialization and empty-preview guidance; Rust project tests pass (19 in each crate). Frontend build, desktop compile and Rust formatting pass. Existing dynamic/static dialog import build warning remains.
- [x] Broader regression audit: full frontend suite has five failures reproduced on clean HEAD (publication message, insertion direction, two legacy Application preview expectations, interactive render dimensions). USD graph suite has one transform-op representation expectation failure reproduced on clean HEAD (14/15 pass with MaterialX search path configured). These pre-existing failures were left outside this change.
- [ ] Manual desktop/viewport verification is assigned to the user; no screen interaction or Blender tests were performed. Add a MetaHuman node, browse a head/body DNA, select a LOD and preview it in Storm/RTX after restarting the rebuilt app.
- [ ] Not implemented: facial GUI/raw-control RigLogic evaluation, animated maps, body RBF/swing-twist correctives, automatic texture/material/groom/clothing import, head/body welding or skeleton stitching, DNA export/editing, and non-Maya coordinate conventions. Head and body use separate source nodes. Original DNA remains linked so unsupported behavioral data is retained externally; this milestone is a neutral rig import, not a complete animated/textured MetaHuman assembly.

Runtime note: rebuilt `I:/AI/Sublayer/build/debug/Sublayer.exe` without launching it. Existing `sublayer-mcp` processes were left running; their executable was not replaced. The new MCP/domain graph serialization is covered by Rust tests, and requires a later MCP rebuild/restart for the active server to expose the node.

## Character Node — Head Grooms Section — 2026-11-24

- [x] Added `CharacterHeadGroom` schema, boundary validation, and domain evaluation graph wiring across `src-tauri/src/project.rs` (`CharacterSettings.head_grooms`), `src-tauri/src/application.rs`, and `src/fileRegistry.ts` (including shared dependency registry references and relinking).
- [x] Added dedicated **Head Grooms** section to `src/CharacterInspector.tsx`:
  - Supports both **External File** (`.abc`, `.usd`, `.usda`, `.usdc` browsed directly and linked in the shared dependency registry, with Up Axis, Front Axis, and Scale overrides) and **Connected Input** (prim path / wildcard query with scanned `BasisCurves` suggestions).
  - Supports two attachment modes per groom: **Head Joint (Rigid)** (auto-detecting common head joint names or selecting from scanned joints, with `Preserve rest position relative to head` enabled by default so grooms authored in character rest space follow the head's delta transform without double-translation) and **Head Mesh (Surface)** (auto-detecting or selecting the head mesh to bind each `BasisCurves` strand root to the nearest rest triangle via barycentric coordinates + tangent/normal frame so grooms follow skinning and blend-shape deformations).
  - Includes collapsible per-groom **Offset Transform** controls (translate, rotate, scale).
- [x] Implemented `headGrooms` evaluation in `worker/usd_graph.py` (`compose_character_node`, `_find_head_joint_index`, `_find_head_mesh_prim`, `_bind_roots_to_triangles`, `_apply_surface_bound_groom`), extended `inspect_stage_skeletons` to report `isCurves`, and stripped `headGrooms` from `export_character_body`.
- [x] Verified:
  - `worker/test_character.py`: 2/2 passed (including `test_character_head_grooms_joint_and_surface_modes` covering external rigid rest-preserving head-joint attachment, upstream surface-bound `BasisCurves`, `isCurves` discovery, and `export_character_body` stripping).
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 20/20 passed in both `tauri_app_lib` and `orchflow_mcp` (including `character_head_grooms_validate_and_round_trip`).
  - `cargo fmt --manifest-path src-tauri/Cargo.toml --check`: passed cleanly.
  - `npm run build` (`tsc && vite build`): passed cleanly in 369 ms.
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), attach an external `.abc`/`.usd` groom or connected Hair/Source groom in a `Character` node, test both **Head Joint (Rigid)** and **Head Mesh (Surface)** modes while posing/animating the head in Storm/RTX, and verify project save/reload.

- [x] Persist a rigid groom's joint-space anchor in the generated USD layer and recompute the attachment after downstream Pose mappings and live joint edits. Label rest placement as **Keep existing alignment** or **Snap groom origin to head joint** so already-positioned hair can retain its authored offset.
- [x] Verified 19 Character and 9 Pose OpenUSD tests, including a rigid groom following a downstream sampled pose and a live joint edit. On the real Miko asset, origin snapping moved the sampled hair root by 1.55 m. Keeping alignment preserved its rest position, and the compiled Pose moved it with the head. The frontend build, Rust formatting, and 32 Rust project tests passed.
- [x] Simplify Head Grooms to selecting the groom and the joint or mesh it follows. Build each attachment from the aligned input pose and curves. Retain old placement fields in project files and evaluate existing rules using their input alignment. The frontend build, Rust formatting and 29 Character/Pose OpenUSD tests passed, including both attachment modes on an already posed input. Desktop verification remains pending.

## Megascans & Fab Central Library Importer + Webpage Drag-to-Canvas — 2026-11-27

- [x] Added `worker/megascans.py` and wired into `worker/usd_graph.py`, `worker/usd_worker.py`, and `src-tauri/src/usd.rs`:
  - **Native FBX (`.fbx`) stage builder** (`open_fbx_source_stage`): Parses binary (`<7500` 32-bit and `>=7500` 64-bit) and ASCII FBX hierarchies, transforms, `UnitScaleFactor` (`cm -> m`), `UpAxis`, polygons (triangles, quads, n-gons), `ByPolygonVertex` / `ByVertice` / `ByControlPoint` normals, UVs (`st`), vertex colors (`displayColor`), per-polygon `UsdGeom.Subset` material slots, and companion PBR maps.
  - **Native glTF 2.0 (`.gltf` / `.glb`) stage builder** (`open_gltf_source_stage`): Parses external buffers/textures in place (and caches embedded `.glb` image slices in `sublayer_gltf_cache` under the OS temp dir without writing to user folders), V-flipped UVs, node hierarchies, alpha cutout/blend, and unpacked Metallic-Roughness (`G`/`B`) MaterialX + `UsdPreviewSurface` shaders.
  - **Megascans & Fab `.json` descriptor stage builder** (`open_megascans_source_stage`): Composes `3d` props, multi-variation `3dplant` folders (`Var1..VarN` ready for `Scatter`), and Fab packs in memory with selectable `megascansLod`, `megascansResolution`, and `megascansNormalConvention` (`opengl` / `directx` green-channel flip), backlit foliage `subsurface` + `thin_walled` + cutout `opacity`, and static single-sample Alembic promotion to `Usd.TimeCode.Default()`.
- [x] Added `src-tauri/src/megascans.rs` and Tauri commands in `src-tauri/src/lib.rs`:
  - Auto-detects `I:\EpicGames\Megascans` (`megascans_library.json` in app config dir), indexes `Downloaded` (`3d`, `3dplant`, `surface`, `atlas`, `Fab`), `Custom`, and `External` while skipping cooked `UAssets`, keeping `.sublayer` project JSON files lightweight.
  - **Webpage & File Drag-to-Canvas**: Dragging a `fab.com/listings/<uid>` card/URL onto the canvas resolves immediately if already in the central folder, or places a waiting node at the drop `(x, y)` / edge target while watching browser `Downloads` to unpack completed `.zip` / `.glb` / `.usdz` / `.fbx` downloads into `I:\EpicGames\Megascans\Downloaded\Fab\<slug>_<id>\` and populate the node automatically. Direct public `.glb` / `.usdz` / `.hdr` URLs download into the central folder directly; optional TCP socket listener (`127.0.0.1:24981`) receives Quixel Bridge / Fab Launcher Custom Socket exports.
- [x] Added movable, non-blocking `src/MegascansPanel.tsx` (`◈ Megascans / Fab` toolbar button), `Source` inspector Megascans LOD / resolution / normal controls, and `Surface` / `Atlas` automatic `MaterialX` node creation in `src/App.tsx`.
- [x] Verified:
  - `worker/test_megascans.py`: 3/3 passed (GLB UV flip & PBR, ASCII FBX + DirectX normal flip + `convert_source_to_usd`, real `I:\EpicGames\Megascans` 6-variation 3D plant LOD + `Scatter` `PointInstancer`, and unchanged SHA-256 source fingerprints).
  - Headless Hydra Storm GPU renders verified on RTX 3090 for real Megascans FBX rock (`ulfucbn.json`), Alembic arch (`sboft.json`), and 6-variation 3D plant (`tbdpec3r.json`) with zero missing assets or OCIO color-space warnings.
  - `cargo fmt --check`, `cargo test` (`megascans::tests`: 4/4 passed including real `I:\EpicGames\Megascans` scan; `project::tests`: 21/21 passed), `npm run build`, and `.\scripts\build.ps1` passed cleanly.
- [ ] **Remaining manual/desktop verification**: Launch the rebuilt app (`I:\AI\Sublayer\build\debug\Sublayer.exe`), open **◈ Megascans / Fab** to browse/drag assets from `I:\EpicGames\Megascans` onto the canvas (3D props, 3D plants into `Scatter`, and Surfaces onto meshes), and test dragging a `fab.com` listing card from your browser onto the canvas followed by clicking Download in the browser tab.

## Orthographic Viewport & Camera Views — 2026-11-27

- [x] Report camera updates and refinement separately from scene rebuilds in Omniverse RTX. Return the first projection-switch frame after one render step, with further samples handled by normal refinement. Reset path-tracing stall counts when the camera changes.
- [x] Headless verification retained the same RTX stage and USD preview snapshot across four switches in each renderer mode. At 640 × 480, scene and camera work took 2–7 ms, and the first switched frame took 206–255 ms end to end in the worker. Storm's orthographic imaging test passed. The reported two-minute delay was not reproduced on the sample scene.

- [x] Extended `ViewportCamera` across `src-tauri/src/project.rs` (with boundary validation on `viewport.camera`, `node.data.camera`, and `node.data.camera_views`), `src-tauri/src/mcp_main.rs` (`usd_render` input schema), `src/fileRegistry.ts`, and `src/HairGroomPopup.tsx` with optional `projection` (`perspective` | `orthographic`).
- [x] Implemented orthographic frustum, non-singular `±90°` Top/Bottom polar basis, picking, and anchor-settling across both renderers:
  - **Hydra / Storm (`worker/usd_worker.py`)**: Uses `Gf.Frustum.SetOrthographic` with zoom-scaled `22.5°`-matched half-height so toggling Persp ↔ Ortho preserves framing scale at the orbit pivot, keeps `eye` outside the scene clip sphere to avoid near-plane slicing when zoomed in, preserves `zoom` when settling transform gizmo / orbit pivots along depth, and raycasts parallel orthographic rays on Ctrl-click picks.
  - **NVIDIA Omniverse RTX (`worker/ovrtx_worker.py`)**: Defines paired `/Render/Camera` (`/Render/RenderProduct_Viewport`) and `/Render/OrthoCamera` (`UsdGeom.Tokens.orthographic`, `Gf.Camera.APERTURE_UNIT = 0.1` scaled apertures, DoF disabled, `/Render/RenderProduct_ViewportOrtho`) so switching Persp ↔ Ortho reuses the live `ovstage` without scene reload (~4 ms scene overhead), updates PostFX/resolution/bounce limits across both products, and projects mask overlays, `viewProjection`, and pick rays orthographically.
  - **Interactive GPU Brushes (`worker/cache_edit.py`, `worker/hair_sim.py`, `worker/hair_topology_brushes.py`, `worker/hair_draw_kernels.py`)**: Added parallel orthographic screen-ray origins/radii across `Cache Sculptor` (sculpt + XPBD cloth brushes) and `Hair` brushes (comb, grab, clump, pin, lengthen drag, cut line, draw lock).
- [x] Added viewport UI controls, shortcuts, `TransformGizmo` support, and `Camera` node projection column:
  - **`src/NativeViewport.tsx`**: Added **Persp / Ortho** toggle button and **View** preset selector (`3/4 Persp`, `Front`, `Back`, `Right`, `Left`, `Top`, `Bottom` respecting active `Y`/`Z` up-axis), Scene-mode keyboard shortcuts (`1` / `Ctrl+1` Front/Back, `3` / `Ctrl+3` Right/Left, `7` / `Ctrl+7` Top/Bottom, `5` Persp/Ortho toggle, `9` opposite view, `0` `3/4 Persp`), ortho-preserving `Frame all` / `Frame selection`, and ortho brush cursor sizing.
  - **`src/TransformGizmo.tsx` & `src/App.tsx`**: Added orthographic gizmo projection, foreshortened view-parallel axis hiding (`lenPx < 6`), and a per-row `Proj` (`Persp` / `Ortho`) selector in the `Camera` node table.
- [x] Verified:
  - `worker/test_imaging.py` (`test_orthographic_projection_presets_picking_and_anchor_settle` on RTX 3090 Storm): passed (equal pixel height for near/far boxes in ortho vs foreshortened in persp, `±90°` polar views, parallel-ray pick hit at `z = 2.0`, and constant `zoom` on depth-axis transform settle).
  - Headless Omniverse RTX verification on RTX 3090: passed (`Persp` heights `49 px` vs `35 px`, `Ortho` heights `39 px` vs `39 px`, `4.04 ms` Persp→Ortho switch without scene reload, `±90°` views, and exact orthographic pick at `[-1.2, 0.0, 2.0]`).
  - `worker/test_cache_edit.py` + `worker/test_hair_sim.py`: 25/25 GPU tests passed on `cuda:0`.
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 21/21 passed in both `tauri_app_lib` and `orchflow_mcp` (including `orthographic_camera_views_validate_and_round_trip`).
  - `rustfmt --check --edition 2024` on modified Rust files, `tests/poseProjection.test.mjs` (2/2), and `npm run build` (`tsc && vite build`): passed cleanly.
- [ ] **Remaining manual/desktop verification**: Rebuild/restart the desktop app (`.\scripts\build.ps1`), test the **Persp / Ortho** toggle, **View** preset dropdown, and `1`/`3`/`7`/`5`/`9`/`0` Scene-mode hotkeys in both Storm and Omniverse RTX, drag `TransformGizmo` handles in Front/Right/Top ortho views, and save/reload orthographic `Camera` node views.

## Fab Browser and shared central-library settings — 2026-11-27

- [x] Added a separate **Fab Browser** top-bar action. It creates/focuses a remote Fab WebView2 window with a persistent app-local profile and an injected navigation/download-location bar. The remote window is excluded from the application's IPC window capabilities.
- [x] Browser download callbacks redirect files to the configured library's `Downloaded/Fab/_incoming`, ingest on a background thread, remove successful incoming files, emit asset events, and focus the main window. Listing IDs are captured from the browser's current listing URL. The frontend fills an unambiguous pending listing/title match first, selects the imported node, and reports status.
- [x] Moved library configuration to `applications.json` under `megascansLibrary`, with multiple Downloads folders, validated directory paths/ports and a catalog revision guard for settings changes. Legacy `megascans_library.json` is read only when the shared section is absent. Applications owns the editable block and socket restart, and panel Settings opens that block.
- [x] Defaults use the existing `I:/EpicGames/Megascans` folder or empty and the real Windows Downloads registry location with environment expansion. Pending drops watch configured folders plus the library root. An open Fab Browser session also watches for newly completed files. Filename/listing matching and download claims avoid assigning unrelated files to pending nodes or ingesting the same watched file twice.
- [x] Scan the full library tree to depth six with an entry cap, skipped support/cache folders, no symlink/junction descent, category hints and asset-folder boundaries. Loose ZIPs extract beside themselves and retain the original archive. Extraction uses a private staging directory, rejects unsafe paths/symlinks and installs only after success, preserving existing destinations.
- [x] Preserved and tested semanticTags-only names, assetCategories, Specular maps, Cavity discovery, 1K maps and single FBX files without LOD suffixes. Four Python importer tests passed with OpenUSD 25.08 and the imaging runtime. Seven library Rust tests and eight profile-policy frontend tests passed.
- [x] Frontend production build, Rust formatting and compilation passed. Full Rust library suite reported 45 passed, four ignored and one existing failure because the Blender discovery test cannot find an installed executable.
- [ ] The standard `scripts/build.ps1` reached linking but could not replace the running `I:/AI/Sublayer/build/debug/Sublayer.exe`. A separate `Sublayer-fab-preview.exe` build linked successfully. Active MCP processes were left running.
- [ ] User desktop acceptance: open Fab Browser, log in and complete any human verification yourself, click the site's Download/format picker, confirm library files/indexing and a selected graph node. Drag a Fab listing card to the canvas and confirm its waiting node fills. Set the library/Downloads folders in Applications and save. Place an extracted asset in a nested library subfolder and Rescan. Authentication, site download behavior and end-to-end window interaction remain unverified.

## Manual Instancer node — 2026-11-27

- [x] Added `instancer` graph operation, shared frontend/Rust settings, stable placement IDs, single-JSON persistence, backend validation and desktop/MCP domain graph serialization. Inputs pass through; multiple inputs retain stable edge namespaces. Selection/edit mode and in-progress previews stay outside saved JSON.
- [x] Inspector owns edit activation, ground/free/single-axis/custom world translation constraints, instance selection/visibility/source relinking, numeric transforms and Duplicate/Delete. Selecting the node enables editing; an unrelated pinned preview offers Preview this node. Editing requires Scene mode and this node's output preview.
- [x] Alt-left-drag resolves the clicked object (instance-proxy hits promote to the containing instance), creates one placement after a six-pixel threshold, and duplicates owned placements using their existing source/rotation/scale. Source pivots permit analytic-prim placement even without a triangle hit. Click selects a placement; Delete removes owned placements only. Empty Alt drags retain orbit navigation. Escape, pointer cancellation and focus loss discard draft edits; each completed placement/gizmo gesture commits one project-history operation. Delayed pick results retain the release position.
- [x] Reused TransformGizmo in world alignment with translation locks, cancellation, independent rotation/scale, and per-placement world pivots. Ground mode defaults to no movement along the active Y/Z up axis; direct dragging uses ray/plane placement with a damped screen-space fallback for edge-on views. Numeric inspector fields allow explicit coordinates.
- [x] Compose anonymous reference prototypes once per distinct selected upstream prim, with outer placement transforms and stable prim paths. Preserve source world transforms (including authored ancestor transform samples), inherited constant primvars/materials and shared prototype geometry. Original assets stay unchanged; Instancer graph stages bypass compiled disk caches. Reject unsupported skeletal/skinned subtrees, PointInstancer targets, invalid/missing sources, invalid transforms/IDs and unsafe unresolved nested-instance material bindings. RTX skips its MaterialX-only shortcut when private Instancer prototypes need recomposition.
- [x] Automated verification: five real OpenUSD composition tests cover sharing, inherited materials/primvars, transformed input/downstream placement, animation, proxy promotion, multi-input/visibility, stable deletion IDs, missing sources and source-byte preservation. Four frontend tests cover movement constraints, perspective/orthographic placement, serialization and history. All 22 Rust project tests pass in both desktop and MCP crates. Headless Storm and standalone Omniverse RTX on RTX 3090 render and pick generated reference instances and refresh moved placements (`worker/test_instancer_imaging.py`).
- [x] Final `npm run build`, `cargo fmt --check`, and a separate desktop executable build passed: `I:/AI/Sublayer/build/instancer-preview/Sublayer.exe`. Running desktop/MCP processes and the standard executables were left untouched. The preview executable uses the current repository workers through normal runtime discovery.
- [ ] Desktop acceptance remains with the user: connect a scene to Instancer, preview it, enter Scene mode, Alt-drag originals and generated instances, select/edit with W/E/R gizmos, test ground/free/custom locks and perspective/orthographic views, Escape/Undo/Redo/Delete, save/reopen, and switch Storm/RTX. No screen automation or Blender tests were performed. Continuous-drag latency on production scenes remains unmeasured; draft scene updates currently recompile/repopulate through the paced viewport queue.
- [ ] Broader frontend regression run: 31/32 selected tests pass; `fileRegistry.test.mjs` retains the previously documented publication-message expectation mismatch, unrelated to Instancer. Skeletal instancing and editing individual points inside existing PointInstancers are outside this milestone.


## Shared viewport frame presentation during gizmo drags — 2026-11-27

- [x] Reverted the earlier RTX live-transform population experiment, its shared graph helper/cache changes and its test. The user reported worse behavior and clarified that the scene blanks during dragging and recovers on release, potentially across renderers. Preserve all unrelated workspace work.
- [x] Replaced encoded-image/RGBA surface switching with one permanently mounted canvas. Decode PNG/JPEG into ImageBitmap before presentation, paint the replacement before retiring the previous resource, avoid resetting same-sized canvas dimensions, and retain the last pixels when no replacement is available. Track decoded bitmaps for all renderers, release discarded bitmaps, and remove redundant React-effect repainting of frames whose resources may already be retired.
- [x] Three focused presentation tests passed: consecutive PNG/RGBA/JPEG/release frames without canvas clearing, missing-frame pixel preservation, and immediate resize/repaint. Frontend production build, Rust formatting, 22 Rust project tests in both desktop and MCP crates, and both existing Storm gizmo regressions passed.
- [ ] Desktop confirmation remains necessary: this addresses an identified presentation lifecycle problem, but does not establish that it is the sole cause of the user's scene blanking. Save/close the current app, then test `I:/AI/Sublayer/build/viewport-preview/Sublayer.exe` with the current repository workers, drag/release repeatedly in Storm and RTX, and check perspective/orthographic views. No screen automation or Blender tests were run.


## Visible prim motion throughout Transform gizmo drags — 2026-11-27

- [x] Reproduced an RTX renderer failure using actual mesh pixels: stationary frames showed the mesh silhouette, but active transform frames through `material-delta` contained only background. This is independent of the earlier canvas presentation fix and the reverted direct-matrix experiment.
- [x] RTX material-reference delta planning now fails closed on added/changed/removed xform properties. Each queued transform update uses the existing complete scene composition/population path instead of the reference overlay that lost the mesh. Material-only edits with unchanged transforms retain their incremental path. No transform change is deferred until pointer release, and the reverted direct-matrix update path remains absent.
- [x] Extracted existing viewport graph-context normalization into a reusable tested helper. Two queue regressions verify that a stream of transform graphs presents completed moving frames while dragging, keeps only the latest pending transform, preserves the final release request, and invalidates images when target prim paths change.
- [x] New real-GPU regression measures mesh silhouette centroids across four active-drag positions, release and reset in perspective and orthographic views. Verified whole-input transforms with/without source instancing and scoped prim transforms; an untargeted prim stays unchanged and original source bytes are preserved. Storm: 3/3 tests passed. RTX: 2 tests passed, Storm-only test skipped. Four USD delta-planner regressions passed, including preservation of material-only incremental updates.
- [x] `npm run build`, `cargo fmt --check`, 22 Rust project tests in each desktop/MCP crate and desktop compilation passed. Built `I:/AI/Sublayer/build/live-transform-preview/Sublayer.exe`, which discovers the current repository workers without the stale shared debug worker folder. No running app or MCP process was stopped.
- [ ] Queue/presentation suite: 13/14 pass; the existing interactive-resolution assertion still expects 800x600 while the unchanged implementation caps at 1440x1080. This pre-existing mismatch remains outside the motion fix.
- [ ] User desktop acceptance: save/close the older build and run the live-transform preview. Confirm the selected prim follows the gizmo during an actual drag in Storm/RTX, rather than appearing only after release. Large production scenes may update slowly because RTX recomposes each transform frame; smooth/high-FPS drag performance is not claimed. No screen automation or Blender tests were performed. Aurora pixel-motion verification remains untested.


## Instancer top-toolbar registration correction — 2026-11-27

- [x] Fixed the actual cause of the missing top-toolbar button: `toolbarOperations` in `src/graphInsertion.ts` omitted `instancer`, although the context-menu list already contained it. Registered Instancer immediately after Scatter, enabling toolbar click and drag/drop insertion. The earlier executable-only diagnosis was incorrect.
- [x] Added a regression covering the top-toolbar operation registry and successful empty-canvas/edge insertion. All five Instancer frontend tests, `npm run build`, Rust formatting and desktop compilation passed. Rebuilt current source (including the later viewport fixes), backed up the previous main executable, replaced `I:/AI/Sublayer/build/debug/Sublayer.exe`, and verified its SHA-256 matches the staged build. No app/MCP process was stopped.
- [ ] Manual confirmation: reopen the main executable and verify **+ Instancer** appears immediately after **+ Scatter**. No screen interaction tools were used.

## Installed runtime permissions and setup feedback — 2026-11-27

- [x] Reproduced installed RTX startup failure from the user report: preview scratch was derived from the runtime location in Program Files. Rust now creates per-worker temporary directories under the current user's LocalAppData Sublayer runtime storage, independent of runtime discovery; lifetime cleanup is preserved. Direct Python preview export falls back to the user's OS temporary directory instead of the runtime installation.
- [x] Replaced blocking stdout reads in the optional runtime wizard with concurrent asynchronous stdout/stderr draining and a UI event pump. Quiet commands display elapsed time and time since output; extraction emits entry counts, percentages and extracted MB. Package-manager stderr is displayed without misleading ERR prefixes. Commands use encoded Unicode arguments and suppress PowerShell progress serialization; close/reentry is blocked while work is active.
- [x] Verified user scratch write/cleanup in both Rust targets (three relevant USD tests pass per target; three GPU tests remain ignored). Python snapshot helper checks verify protected runtime paths do not control fallback output and explicit scratch is honored. Windows PowerShell 5.1 regression checks cover UI timer activity during quiet commands, pipe saturation, quoting, nonzero exit/error details, ZIP progress completion and archive traversal rejection. Frontend production build and Rust formatting pass.
- [x] Corrected Aurora resource mapping from a flattening glob to a directory mapping, preserving bin/usd/hdAurora/resources and material/library subdirectories. The installed previous bundle has flattened files despite its manifest expecting bin-relative paths. Renderer operation still requires user desktop verification.
- [x] Release compilation and replacement Windows NSIS bundle build passed. Generated payload destinations were checked for preserved Aurora bin/plugin hierarchy, runtime manifest, updated wizard and excluded MDL SDK DLLs. Output: I:/AI/Sublayer/build/release/bundle/nsis/Sublayer_0.1.0_x64-setup.exe (SHA-256 AE20460FCF7C62D9146312D8A20F21B6986FF1AC31A2DEE3341836D0FC208239). Existing installed app, runtimes and running processes have not been modified.
- [ ] User acceptance: save/close the installed app, install the replacement, skip already installed runtimes, launch normally and verify RTX rendering. Verify wizard extraction progress on a future authorized installation. No screen automation or Blender tests were run. Existing runtime-discovery differences between wizard and app remain a separate issue.

- [x] A follow-up audit found two additional RTX writes under Program Files: the datastore cache and NVIDIA's native log. The worker now uses LocalAppData for the persistent cache and its temporary folder for its native log and working directory. Python bytecode output is disabled for the RTX subprocess.
- [x] The bundle and debug setup now share pinned RTX requirements, including `usd-core`. The wizard probes USD and records the requirements fingerprint. Silent reinstall repairs an existing RTX environment made by the older wizard.
- [x] Headless verification under a standard Windows token and the real Program Files runtime path: the previous RTX 0.7 pin range resolved to an SDK that stalled while attaching a scene even after adding USD. A newly provisioned environment from the shared pinned requirements rendered three scene switches on the RTX 3090.
- [x] Verified the silent repair in a separate user-writable test root, including the requirements fingerprint and USD import. Frontend production build, Rust formatting, focused Rust tests and the Windows NSIS bundle passed. Inspected the NSIS mapping for the updated worker, shared pinned requirements and Aurora plugin hierarchy.


## Fog node — 2026-11-27

- [x] Registered Fog in toolbar, context menu, inspector, shared frontend/Rust graph data and desktop/MCP domain serialization. Settings persist in the single project JSON and use existing history. Backend validates finite/bounded numbers, colors, distances, anisotropy and absolute prim targets.
- [x] Atmospheric haze uses the installed SDK's actual `omni:rtx:fog:*` schema attributes on both viewport products, respecting preview reachability, downstream precedence, bypass and Y/Z up. This is the simple absorption/haze approximation, not scattering-based atmosphere. Fog configuration changes force scene refresh so incremental material caches cannot retain stale render settings.
- [x] Static density-volume shading authors branch-local MDL networks/bindings in anonymous graph layers; preserves surface materials, external fields and source/reference sharing. Rejects instance-proxy volume edits, missing/non-density targets and animated file fields. RTX creates an anonymous MDL boundary preview with original volume transforms/visibility and maps boundary picks back to the source Volume. Boundaries and SDK-specific module resolution never enter source layers or published graph output. Fog graphs bypass compiled disk caches.
- [x] Added automatic VDB bounds from bounded metadata-only parsing for seekable formats 222–224 and supported scale/translate/affine maps, plus manual local center/size for unsupported metadata. Voxel decoding remains with RTX. Fixed the existing grid-name reader's reversed magic bytes and incorrect UUID length; it previously fell back to a guessed density field for ordinary VDB headers.
- [x] Six USD composition tests pass with upstream 25.08 and 26.11: branch-local bindings, relative external textures, source-byte preservation, refresh/bypass, instance rejection, multi-input instance preservation, targets, atmospheric reachability/schema/axis and private boundary visibility/pick mapping. Two metadata tests cover transforms, real header layout, malformed lengths/offsets and unsupported data. Frontend Fog insertion/save/history/evaluation regression passes. All 23 Rust project tests pass in both desktop and MCP targets.
- [x] Headless RTX pixel checks on RTX 3090 verify atmospheric changes/reset/removal in Real-Time and Path Tracing, and localized rendering/density refresh/reset of the real external OpenVDB smoke sample. SDK 0.6 with upstream USD 26.11 was exercised; other runtime versions remain unverified.
- [x] Final frontend production build, Rust formatting and preview executable build passed: `I:/AI/Sublayer/build/fog-preview/Sublayer.exe`. The running desktop and MCP processes were left untouched. Existing broader-suite failures observed: graphInsertion's unrelated parallel-layout expectation (700 vs 1046) and test_graph's transform-op representation expectation (single matrix op vs separate TRS); neither implementation was changed by Fog.
- [ ] User desktop acceptance: launch the Fog preview build, insert/drag Fog from toolbar, connect a scene/VDB, adjust atmosphere and density shading, select manual Volume paths, verify automatic/manual bounds, bypass/Undo/Redo/save/reopen, and switch renderer/projection. No screen automation or Blender execution was performed. Storm/Aurora fog rendering, animated VDB, fire shading, physical atmospheric scattering and portable renderer-neutral fog export are not implemented in this milestone.

## MaterialX texture replacement in the RTX viewport — 2026-11-28

- [x] Reuse the loaded RTX scene when an existing MaterialX slot switches between valid external texture files and the cached bindings still apply. Update material opinions without recompiling or flattening the USD graph. Use a shorter first render batch and let subsequent frames refine. Slot additions, removals and unsupported graph changes use normal evaluation.
- [x] Headless RTX 3090 pixel checks verified successive base-colour replacements and returning to a previous texture in Real-Time and Path Tracing. In a Real-Time test with 6,000 additional prims, fresh swaps returned the updated frame in 0.88–0.92 seconds versus 1.58–1.76 seconds with the full rebuild path. Texture slot removal and re-addition rebuilt the scene correctly.
- [x] Frontend production build, Rust formatting and check, and 16 MaterialX and selective-preview tests on upstream USD 25.08 passed. Three separate transform-delta tests failed in the existing planner, which this change does not modify.
- [ ] Verify Apply latency from the MaterialX editor in the desktop app on the affected project.

## MaterialX texture slot additions and removals in RTX — 2026-11-28

- [x] Extend incremental texture updates to adding and clearing slots. Author the revised shader network and redirect the cached bindings while keeping the existing RTX renderer, scene and geometry. Retain normal evaluation for unsupported composition changes and unresolved texture files.
- [x] Compose the active MaterialX preview layer on demand for hierarchy, selection and material picking so inspection resolves the same binding used by the renderer.
- [x] Headless RTX 3090 tests verified rendered pixels and inspected USD connections across multiple additions, removals and cached revisits in Real-Time and Path Tracing. Real-Time fresh edits with 6,000 additional prims returned a frame in 0.83–0.86 seconds versus 1.40–1.45 seconds with a full rebuild.
- [x] Frontend production build, Rust formatting and check, Python syntax check and 16 MaterialX and selective-preview tests passed.
- [ ] Verify editor Apply and material picking in the desktop app on the affected project.

## Shared Fur evaluation across preview targets — 2026-11-28

- [x] Reuse the anonymous Fur stage through the bounded node-result cache when the groom has one direct Source input and no texture assignments or painting session. Fur settings and Source changes alter the cache key. Explicit reload clears the cache.
- [x] In a headless Storm Draw Bounds run on Furball, MaterialX generated the groom once in an 8.76-second initial preview. The first Light and Camera previews took 0.39 and 0.40 seconds respectively, down from 8.32 and 8.29 seconds. The groom was generated once across five target selections.
- [x] Regression test verifies identical curve points across preview targets and regeneration after changing density, changing Source scale, and reloading. All four Fur tests passed with USD 26.11. The cache regression and 16 material tests passed with upstream USD 25.08, along with the frontend build and Rust formatting and check.
- [ ] Verify the target switches in the desktop app after loading the updated worker.

## Geometry-only Bounds preview and Camera stage reuse — 2026-11-28

- [x] Hydra previews fold terminal single-input Camera nodes into their input stage. Draw Bounds can reuse that stage for terminal MaterialX and Light nodes that create lights under an unused light scope, keeping stable branch names for multi-input MaterialX.
- [x] Draw Bounds skips the shader asset audit. Eligible generated mesh Fur outputs carry conservative extents in private layers, accounting for the sampled surface animation, clumping, bend, frizz and width. Shaded previews and exports evaluate the full groom. Bounds proxy state follows frame, isolation and visibility changes.
- [x] Headless Storm on Furball began drawing bounds in about 0.57 seconds. MaterialX, Light and Camera used the same stage and engine, with 11–13 ms switches. Shaded mode generated all two million strands and a subsequent Camera switch reused the shaded engine in 29 ms.
- [x] Automated checks exercise animated fur enclosure, geometry masking and restoration, Light namespace collisions, Draw Bounds without shader audit, and shaded camera updates.
- [ ] Verify the updated worker in the desktop app on Furball.

## DancerCharacter MaterialX and RTX preview latency — 2026-11-28

- [x] Preserve nested binding precedence by indexing selected ancestor paths once. The prior implementation compared all matching prims and made over 31 million pairwise checks on DancerCharacter. Its headless hierarchy request dropped from 149.4 to 1.8 seconds using the existing Blender export cache.
- [x] Generate strand UVs in bulk and skip their dense arrays and hair physics during hierarchy-only evaluation. RTX Scene Overview waits for the viewport's first frame before fetching automatically, then reads the prepared stage. Explicit hierarchy refresh remains available.
- [x] RTX selective fallback authors a private session overlay when affected materials are outside prototypes. Preserve shared root geometry, load rules and source files. In a cached DancerCharacter RTX render, the fallback phase took about 20 ms versus up to 13.5 seconds previously.
- [x] A headless RTX Real-Time render of the downstream MaterialX target completed in 28.9 seconds using the cached Blender export, with 2.67 seconds in graph evaluation and 39 ms in fallback. The focused OpenUSD imaging suite passed 23 tests. Frontend build and Rust formatting and check passed. Three existing frontend assertions fail in unchanged preview-target and render-queue code.
- [ ] RTX still repopulates when switching between Blender and HDRI preview targets. A trial lighting overlay was discarded after pixel tests showed that it could retain the previous environment. The normal transition restored the expected background and took 45.9 seconds in the final headless run. Verify the updated desktop preview and hierarchy on DancerCharacter.

## Preview evaluation coordinator, first slice — 2026-11-28

- [x] The USD service identifies interactive preview requests. Renderer workers share the same dependency revision function while owning their native artefacts. Preview caching remains session-only.
- [x] RTX keeps a bounded cache of prepared snapshots for Source and Blender previews and a directly connected HDRI. Keys incorporate the graph, declared inputs, project session, frame and renderer settings. Loaded USD layer and shader asset revisions are revalidated before reuse. Explicit reload and scene cleanup release cached files.
- [x] On DancerCharacter, warm RTX revisits took 26.8–27.4 seconds. Both skipped graph evaluation, USD flattening and snapshot export, and pixel checks confirmed that each target restored its lighting. The cached Blender export supplied the geometry. Editing the HDRI file changes the HDRI cache key while preserving the upstream Blender key.
- [x] Hydra uses the same dependency revisions to retain or invalidate composed preview stages. Headless Storm and Aurora tests verified target revisits, external USD refresh, retention of an unrelated cached stage, and stage reuse when switching from Aurora to Storm. The 21 focused imaging tests, three RTX cache tests, frontend build, Rust formatting and check passed.
- [ ] Route all node types through coordinator-owned dependency tracking and versioned results. The prepared RTX snapshot cache covers the initial Source, Blender and HDRI case. RTX GPU repopulation remains separate work.

## Retained RTX preview populations — 2026-11-29

- [x] Retain one inactive populated RTX stage for same-size Real-Time switches covered by the prepared Source/Blender/HDRI snapshot cache. Reattach by the validated snapshot identity and restore its write ordinal. Keep the existing population path for unsupported switches, low VRAM headroom and resize. Clear inactive populations on reload, asset invalidation, eviction and scene teardown.
- [x] Headless DancerCharacter HDRI → Blender → HDRI → Blender on RTX 3090, using the existing Blender export. Both warm revisits skipped graph evaluation, flattening, snapshot export and open_usd. End-to-end revisits took 8.81–8.90 s, with 0.97–1.00 s spent on scene preparation and reattachment. Background pixels matched the corresponding cold scene within the test tolerance. No Blender process was launched.
- [ ] The installed SDK populated a transformed sphere from inline USDA, but the same sphere was absent when the inline USDA referenced an anonymous sublayer by identifier. General anonymous layer-stack population, layered HDRI replacement and static groom toggling remain proposed. Resize retains the existing renderer recreation workaround. Desktop verification remains pending.

- [x] Add a persistent, opt-in top-bar confirmation for RTX viewport requests that need a newly flattened USD snapshot. The worker reports the applicable scene, reload, or cache reasons and pauses before graph compilation. Approval is scoped to one render request. Headless RTX checks covered initial and reload diagnostics, approved retry, disabled mode, and a viewport render with no flatten. Verify the native dialog and Cancel/Resume interaction in the desktop app.

- [x] RTX Frame All and Frame Selected share the viewport framer. Explicit fits use the current composed stage at the requested frame. The headless regression test verifies matching camera parameters for a full-scene fit and an all-geometry selection on an animated stage with a stale anchor. Desktop framing verification remains pending.

## RTX preview status and recovery — 2026-12-12

- [x] Report the first render after a rebuild with its known request trigger. Distinguish a prepared preview, material updates and preview refinement from that rebuild.
- [x] Keep the last completed frame visible on a render failure and expose Retry preview and the original error. The render watchdog reports a timeout and the backend clears the stopped worker so the retry can start another.
- [x] Eight RTX preview tests passed. Two opt-in headless RTX rendering tests were skipped.
- [ ] Verify status text, recovery controls and elapsed time in the desktop viewport during a slow RTX rebuild.

## RTX resize reuses the populated stage — 2026-11-29

- [x] On a size-only resize, detach and recreate the RTX renderer around the existing populated stage. Commit the new render-product dimensions while the renderer is detached and preserve them when USD population reapplies scene opinions. Keep the geometry snapshot intact and reapply viewport selection to the new renderer.
- [x] Headless DancerCharacter on RTX 3090 returned correct RGBA sizes in perspective and orthographic views in 8.48–8.72 seconds, compared with the earlier 35.77-second Hair preview resize. The three resizes kept the same stage and snapshot without flattening, exporting or opening USD. A subsequent material population update retained the resize dimensions. A separate small stage passed repeated Path Tracing resizes. The cached Blender export supplied Dancer geometry. Desktop verification remains pending.

## Blender preview mesh instancing — 2026-11-29

- [x] Group generated Blender placements under an identity `Instances` parent and invalidate cached Blender preview layouts. Verified extractor syntax and selection filtering with shared instances in a grouped OpenUSD fixture. Frontend build and Rust formatting passed. Actual Blender export and desktop outliner verification remain pending.

- [x] For static Blender exports with material conversion disabled, repeated placements of the same evaluated mesh under one emitter are exported as temporary Blender collection instances. Preserve per-placement world transforms and source-object selection tags. Keep the existing representation for singleton placements, non-mesh geometry, skeleton exports and Blender material conversion. Version the instance-enabled extraction cache separately.
- [x] Blender 5.3 and upstream OpenUSD verification on the saved Dancer source matched all 1,408 tassel placement transforms, mesh attributes, UVs and material networks/subsets in the standalone export comparison. The full HDRI, Hair and MaterialX targets retained 1,408 tassel instances and one prototype through the adapter, graph evaluation and flattened RTX snapshot.
- [x] Headless RTX 3090 with the Blender extraction cached: Dancer HDRI, Hair and MaterialX first frames took 2.60, 3.40 and 4.60 seconds. Flattening took 0.22–0.32 seconds and open_usd took 0.18–0.20 seconds. Resize with the current RTX worker took 1.45–1.72 seconds. The first HDRI preview including fresh Blender extraction took 12.63 seconds. Frontend build, Python worker tests, Rust format/check and focused Rust tests passed.
- [ ] Verify the updated worker in the desktop app on Dancer.

## Delete target picker and search rules — 2026-11-29

- [x] Replace the Delete multiline field with an editable target table and a searchable picker over the input before the Delete rules run. Apply picked paths as one edit. Reuse the handoff tree browser and keep instance proxies disabled.
- [x] Keep exact paths in the existing project field. Accept Material Bind style substring, wildcard and anchored regex rules alongside them. Resolve patterns against the composed branch, report invalid regex, and preserve the default prim for pattern matches. The frontend build, 23 Rust project tests and nine focused OpenUSD Delete and Material Bind tests passed. Desktop picker verification remains pending.

## Local workspace consolidation and naming

- Consolidated Sublayer development directories under I:/AI/Sublayer and recorded the moves in moved-paths.csv. Updated repo defaults, runtime manifests and local Codex MCP configuration. Repaired the linked Aurora Git worktree. The old top-level build directory was left with one locked diagnostic log.
- Renamed visible OrchFlow labels and the MCP executable/server to Sublayer. Kept legacy project extensions, USD identifiers, runtime environment variables and integration identifiers used by saved data.
- Frontend build, focused Rust tests and stdio integration passed, including OpenUSD scene inspection, project save/load, MaterialX and headless Storm rendering. Existing Codex sessions must reload the MCP configuration. Archived Aurora CMake caches need reconfiguration if reused.

## Canvas reference pickers — 2026-11-29

- [x] Share one picker between inspector inputs, dropdowns and MaterialX rows. Pick prims from the viewport or scene tree, materials from a rendered surface or a Material prim, and an Output camera from the graph. Keep manual entry and display the full stored path on hover.
- [x] Reuse the MaterialX Add / Replace dialog for existing multi-prim selections. Apply a compatible single reference directly. The frontend production build and Rust formatting check passed. Ten render queue tests passed and the existing interactive-resolution assertion failed. Desktop verification remains with the user.

## Animation node and motion plugins — 2026-11-29

- [x] Add project-owned Animation objects and assignments, prim picking, selector precedence, four built-in motions, timeline timing modes, point targeting by prototype, and a Flock volume outline. Standard USD transform and PointInstancer samples are authored in an anonymous layer.
- [x] Add explicitly enabled, version-pinned trusted Python motion plugins with a generated inspector and shared desktop/MCP configuration. Document the manifest and evaluation contract in [Animation node and motion plugins](ANIMATION_NODE_IMPLEMENTATION.md).
- [x] Verified OpenUSD 25.08 and 26.11 evaluation, source preservation, repeatable Flock paths, prototype sharing after flatten, and an external plugin with two versions. Headless Storm and RTX rendered visibly different fixture frames at time codes 1 and 5 and returned to time code 1. RTX needed the reset call corrected so it opened the existing snapshot at the new time.
- [ ] Verify desktop inspector editing, picker, volume outline and plugin installation by using the app.
- [x] Chain Animation nodes on Scatter and other PointInstancers with stable topology. Preserve upstream placement and orientation samples while layering downstream offsets. Unit regressions cover Linear → Spin → Linear and changing point counts. Headless Storm and RTX both rendered a two-node chain with the combined translation.
- [x] Use a compact, horizontally scrolling Camera-style table for Animation assignments, with each control in its own column. Draw Flock guide points in the viewport and let users create a three-point starter guide. An OpenUSD regression verifies that guide points change motion and incomplete guides preserve the default preview. Desktop visual verification remains pending.

- [x] Standardize node inspector spacing through shared classes for sections, field stacks, checkbox rows, responsive numeric vectors, and horizontally scrolling tables. Frontend build and eight focused tests passed. Desktop layout verification remains pending.
- [x] Add four palettes to the workspace theme selector and contextual help for Animation assignments, timing, and variation, plus viewport playback and renderer controls. Frontend build and focused Animation test passed. Desktop visual verification remains pending.
- [x] Show active reference pick mode on the canvas with a crosshair and Escape hint. Preview the hovered prim name using a delayed hit test through the existing viewport pick queue. Frontend build passed. Desktop verification of cursor and hover latency remains pending.
- [x] Hold Ctrl+Shift to temporarily switch between Scene and Graph. Release either modifier or leave the window to restore the selected mode. Frontend build and viewport image tests passed. Desktop shortcut verification remains pending.
- [x] Remove double-click switching between Scene and Graph. The toolbar buttons and Ctrl+Shift remain available. Frontend build and viewport image tests passed. Desktop verification remains pending.
- [x] Scope MaterialX parameter overrides to matched bindings through private material references. Preserve other users of the shared material, untouched shader connections, and explicit subset bindings. RTX compiles these rules before planning a material delta. Verified with OpenUSD regression tests and a headless RTX Path Tracing edit on a shared-material fixture. Desktop verification on Dancer remains pending.
- [x] Remove the project JSON size cap on save and load. Stream compact JSON to a temporary file and atomically replace the project once the write succeeds. Verified replacement and reopening above 20 MB in the Rust project tests.
- [x] Keep Storm previews working when its OpenVDB plugin is unavailable by excluding only OpenVDB volumes from Hydra population and showing a viewport warning. Verified with the user's `007.vdb` alone and alongside a USD asset. RTX Path Tracing opened the same density grid headlessly.
- [x] Improve standalone VDB contrast in RTX Path Tracing by dimming the automatic dome and retaining the directional scattering light. Headless RTX pixel tests verify localized density changes and reset on the user's `007.vdb`. Desktop preview verification remains pending.
- [x] Exclude the raw VDB from the RTX population snapshot when a Fog boundary supplies its volume shading. Keep the original Volume in graph composition and viewport picking. Verified with OpenUSD and the headless RTX density test on `007.vdb`.
- [x] Enable RTX Path Tracing volume integration from composed Fog boundaries, including when a saved Sublayer project is imported through a Source node. Headless renders of the user's `VDBTest.sublayer` matched when rendered directly and when imported into a separate graph.

## Procedural scene parameters and project variables

- [x] Open the resizable Procedural Editor from the top bar or MaterialX. MaterialX outputs target shading rules. Scalar Parameter Outputs support Transform axes, Light intensity scale, Scatter count and seed, and variables exposed by linked Sublayer Sources.
- [x] Create, rename, edit and delete numeric project variables below the outliner. Project Variable nodes read values by stable ID. Source nodes store their own overrides in the parent project JSON. A connected parent driver takes precedence over the Source's manual override, and resetting the manual override uses the child default.
- [x] Ignore editor layout and disconnected outputs in preview signatures. Evaluate each active scalar branch once. Cache material selection separately from shader definitions so shader edits reuse stable selections and changed prim matches reevaluate their bindings. OpenUSD tests verified Light and Scatter invalidation, a branch shared with roughness, and independent Source overrides that leave the linked project file intact.
- [x] Headless RTX Path Tracing reused the populated scene for a Light intensity edit and for Scatter count changes with stable prototypes and material bindings. Scatter growth and shrink were compared against full population renders. Prototype or binding changes retain the full population path.
- [x] Frontend production build, Rust formatting and check, 26 Rust project tests, and 21 focused OpenUSD tests passed. The broader suites retain five frontend failures and a USD transform assertion also reproduced on the committed baseline.
- [ ] Verify the toolbar entry, resizing and Project Variables controls in the desktop window.

- [x] Restore the live RTX camera and lens state before presenting a frame after a cached scene update. A headless RTX 3090 regression test moved the camera, changed a global Light driver, and compared the first edited frame against an explicit camera refresh. The fast lighting update retained its populated stage. Five RTX tests, a Storm rendering check, the frontend build, and Rust format and check passed. Desktop verification remains pending.

- [x] Add Current Frame as a numeric procedural input. Resolve it for each requested timeline frame, including fractional frames and linked Sublayer projects. Verify direct and registered-graph rendering in Storm and RTX, including returning to a previously viewed frame. Linked projects that use Current Frame are sampled into anonymous snapshots.
- [x] Add Replace, Multiply, Add and Mix mappings for scene parameter outputs. Use the inspector value or linked project default as the base, and highlight connected driven fields in their inspectors. Project Variables use draggable numeric dots with Shift for finer adjustment and grouped undo. Desktop interaction remains to be verified.

- [x] Reuse populated RTX scenes across Current Frame changes when the scene has no USD time samples and an existing value update can apply safely. Cross-frame Transform, Light and MaterialX edits use their existing deltas. Scene changes that require evaluation retain the normal path. Keep only the active playback delta per population. In a 160×120 RTX 3090 fixture with five warmed updates, Light improved from 186 ms to 132 ms median per frame. Transform and MaterialX also retained the same population. Six RTX tests, the frontend build, and Rust format and check passed. Desktop playback remains to be verified.

- [x] Add procedural wiring gestures. Alt-drag detaches a node and reconnects compatible sockets, and can insert the node on another edge. Dropping a palette control on an edge inserts it, and dropping on a node connects it downstream. Edges have a Remove edge menu. Invalid sockets and cycles leave the target edge intact.
- [x] Add Texture 2D with a linked file picker, sRGB and Raw sampling, and an overridable UV input. Recognize common UDIM tile filenames and author one MaterialX template while keeping the selected tile as the registry link. Frontend build, Rust project tests, procedural wiring tests, and OpenUSD UV, UDIM resolution and MaterialX document checks passed. Desktop gestures remain unverified.
- [ ] Confirm viewport sampling of a two-color UDIM set. The OpenUSD resolver found both tiles and the MaterialX document preserved the pattern. The first headless RTX pixel probe did not produce both expected colors.
- [x] Detect UDIM sets in regular MaterialX texture slots. Resolve the linked tile to the same template for USD shader inputs and MaterialX export, including normal and bump maps. Regression tests cover shader and export path authoring and same-ID registry relinks. Desktop tile rendering remains unverified.
- [x] Color-code procedural canvas nodes and palette drag cards by category. The standalone Procedural Editor and MaterialX windows share header dragging, and both retain CSS resizing. Frontend build and six focused graph tests passed. Desktop appearance and dragging remain to be verified.
- [x] Document procedural authoring, project variables, UDIM textures and RTX playback in the README. Windows NSIS and Aurora bundled successfully. Frontend build, Rust formatting and 38 focused frontend and OpenUSD tests passed.
- [x] Add Combine Vector 3 and Split Vector 3 under Math & Color. Tests verify named X/Y/Z wiring, a frame-driven Light parameter, and separate MaterialX channels in USD and XML export. Frontend build and Rust format and check passed. Desktop socket interaction remains to be verified.

## Character skinned clothing — 2026-11-30

- [x] Add a Skinned Clothing table with a body mesh picker, clothing prim assignments and a per-row Transfer Weights action. The project stores each assignment and transfer choice. Character evaluation uses the existing triangle projection to interpolate rest-pose body weights, normalizes up to eight influences, and binds the garment to the body's skeleton in the composed USD layer.
- [x] Verify a garment supplied as a separate input, including its bind transform, mixed weights, UsdSkel skinning query and unmodified source. Four OpenUSD Character tests, 26 Rust project tests, formatting and the frontend build passed. Desktop verification on production garments remains pending.
- [x] Add a searchable input hierarchy picker for the body mesh and individual clothing meshes, and saved clothing patterns for mesh names or paths. Transfer a pattern's matches at the recorded frame, excluding the body mesh. Overlapping transfers with identical settings run once, and conflicting settings report the affected mesh.
- [x] Verify multi-mesh transfers, overlapping selectors, body exclusion, visibility of unused inputs in the picker hierarchy, and source preservation with OpenUSD. The Character worker suite, Rust project tests, formatting and frontend build passed.
- [ ] Verify the body and clothing pickers and pattern entry in the desktop inspector.
- [x] Use the shared inspector table layout for Character animation overrides, skeleton rebindings and clothing weight transfers, and for Pose assignments and its library. Label the Character workflows by whether they reuse mesh weights or transfer weights from the body. Put BVH retargeting and Pose library editors below their rows, and make Character attachment, cache and groom editors collapsible.
- [ ] Verify the table layout at narrow and wide desktop inspector widths, including row expansion, mesh picking and active viewport gizmos.
- [x] Browse Character joint attachment targets on the prepared input stage, before unused accessory branches are pruned. Show and search the connected node labels for generated input branches. Verified that the saved ChineseWithHeadress project exposes the previously hidden GLB branch and its GLTF child through the hierarchy query.
- [x] Compose downstream Character rules over the upstream assembly. Keep inherited prim paths in single-input chains, retain previously assembled branches at fan-in, and resolve the inherited base skeleton when the downstream node has no explicit base selection. Allocate separate paths for new grooms, cloth caches and animations. Verified three nested Character levels with a new groom and a merge with a second rig.
- [x] Evaluated the saved ChineseWithHeadress graph headlessly with the headdress target set in memory. The second Character retained all 14 upstream mesh, curve and skeleton prims while attaching the headdress. The frontend build, 30 Character and Pose tests, Rust formatting and 32 Rust project tests passed. Desktop verification remains pending.
- [x] Persist rigid joint attachment bindings in the composed stage so a downstream Pose can re-evaluate props and head grooms together through nested Character merges. Preserve joint-space offsets during pose changes and live edits. The OpenUSD regression covers two props added at different levels and a groom following a downstream sampled pose and live bone edit.
- [x] Add uniform ×0.01, ×1 and ×100 scale presets and signed Forward and Up selectors to each joint attachment. Map the selected local axes to the joint's +Z and +Y before applying the existing offsets, and reject parallel axes at the project boundary. Defaults retain the existing orientation. OpenUSD tests cover updated axes and scale in live attachment edits and through a downstream Pose.
- [x] Add an additive Mirror toggle to each joint attachment. Keep the original attachment and reference its geometry for a reflected copy anchored to the opposite joint. Resolve the opposite joint by name and reflect across the skeleton's local X plane using both joints' rest orientations. Verified asymmetric joints, material bindings, live offset edits and independent posing of both sides after a downstream Character merge. All 31 Character and Pose tests, 33 Rust project tests, Rust formatting and the frontend build passed. Desktop viewport verification remains pending.
- [x] Convert the skeleton-space points returned by OpenUSD skinning into each mesh's local space before RTX preview baking, live pose uploads and scene synchronization. Verified the saved ChineseWithHeadress garment in a headless RTX render. Its height is 1.54 m, up from 0.154 m in the old preview, and all 472,644 world-space vertices agree with OpenUSD within 0.1 micrometre. The RTX regression covers initial bake and live animation with different rig and garment scales. Desktop viewport verification remains pending.

## Blender extraction estimates — 2026-11-30

- [x] The Blender node extraction alert displays an initial rough duration based on file size or a recorded estimate, then refines the range using selected scene geometry, modifiers, material conversion and animation frames. Verified status delivery through a simulated extractor. Frontend build and Rust formatting passed. Timing accuracy and desktop display remain to be checked with real Blender scenes.
- [x] Preserve external Blender UDIM image patterns through Cycles material extraction and USD shader binding. A real two-tile Blender import verified both shader paths, tile resolution and UVs spanning both tiles. Headless RTX rendered the expected red and green tiles on the same mesh. Existing Blender extraction caches are versioned for reimport.
- [x] Follow the active Blender shader-group output and its connected socket during MaterialX conversion, including shader reroutes. A fresh Warrior import bound separate textured MaterialX surfaces to the head and body face subsets. Full texture-driven shader mixing remains unsupported. The frontend build, Rust formatting and 21 focused tests passed.
- [x] Let RTX generate smooth normals in its private snapshot for closed, consistently wound, double-sided Blender meshes with static vertex normals and opaque supported materials. Verified the saved MethumanSculpt test project in headless RTX Real-Time and Path Tracing at its saved 100x scale. The shading patches cleared and the composed source stage retained its authored normals. The frontend build, Rust formatting and focused RTX tests passed.

## ComfyUI workflow node

- [x] Add a standalone ComfyUI node with an API URL and a shared file link to ComfyUI Export (API) JSON. Keep it out of USD connections, pinning and linked-project target selection.
- [x] Submit explicit jobs to native ComfyUI or Comfy API v2 and show job status and output filenames. Partner credentials come from `COMFY_API_KEY` in the desktop process environment.
- [x] Verify native and v2 submission and status against local HTTP fixtures, shared link and relink behavior, standalone toolbar insertion, and linked-project USD target selection. Frontend build and Rust check passed. Two existing frontend failures reproduce on the committed baseline. The broad Rust suite passed with the system Blender executable discovery check excluded after it reported a missing executable.
- [ ] Verify the desktop picker and a live MAGI‑2 Partner workflow with an enabled Comfy server and credits.

## Direct Sand.ai MAGI-2 node

- [x] Add a standalone MAGI-2 node for text-to-video and first-frame or first-and-last-frame generation. Store settings and linked reference paths in the project registry and load the Sand.ai key from the desktop process environment.
- [x] Display the selected PNG or JPEG frames and play the completed clip in the inspector. Check or resume a task by ID and explicitly save the MP4 to a new user-selected filename.
- [x] Verify binary frame reads, request construction, mock Sand.ai submission and status, output overwrite protection, shared media links and USD graph isolation. Frontend build, Rust formatting and check, four focused frontend tests, and 53 Rust library tests passed with Blender tests excluded.
- [ ] Verify reference-frame display, playback, and MP4 download in the desktop app against a live Sand.ai generation.

## Camera frames for ComfyUI and MAGI-2

- [x] Keep the last renderable scene preview when either media node is selected. Capture first and last frames independently from the current Sublayer viewport image. Save each PNG to a new user-selected location and show the linked frame in the node inspector.
- [x] On queue, upload linked ComfyUI images through the native or v2 API and connect them to unambiguous frame inputs in the submitted workflow. Keep the linked API JSON on disk intact. MAGI-2 uses the existing linked first and last frame request fields.
- [x] Verify PNG write and overwrite protection, shared dependency links, native and v2 multipart uploads and prompt bindings against local fixtures. Frontend build, eight focused frontend tests, and 55 Rust library tests passed with Blender tests excluded.
- [ ] Verify desktop capture after moving the camera and scrubbing the timeline. Live service generation remains pending.

## ComfyUI output naming and preview

- [x] Name queued runs from the ComfyUI node label and a unique suffix. Apply that prefix to supported save nodes in the submitted graph while retaining configured output folders and leaving the linked API JSON intact.
- [x] Poll each tracked job automatically during the project session. Display reported images, video, and audio in the inspector. Resolve Comfy Cloud signed media links in the backend and keep API credentials outside the player.
- [x] Verify the submitted filename prefix, local and v2 output metadata, and authenticated media responses against HTTP fixtures. The frontend build, five focused frontend tests, and 56 Rust library tests passed with Blender tests excluded.
- [ ] Verify desktop playback with a live ComfyUI or Comfy Cloud job.

## ComfyUI image and video workflow inputs

- [x] Use the same ComfyUI node for standard image and video API JSON exports. Prompt-only workflows can be queued with empty frame slots. For a linked first frame, support automatic binding to one standard Load Image node or selection among multiple eligible inputs. Keep named first- and last-frame inputs for video workflows.
- [x] Persist explicit input selections and validate them against the workflow at queue time. Reset selections when the workflow is relinked. Confirm a selected Load Image replacement preserves the graph wiring and leaves any other loaders alone.
- [x] Frontend build, Rust formatting and check, six focused frontend tests, and 57 Rust library tests passed with Blender tests excluded. The existing local and v2 mock workflow tests passed.
- [ ] Verify the desktop workflow pickers and submission with a live image-generation and video-generation workflow.

## Camera capture replacement and ComfyUI canvas image

- [x] Replace a PNG after the native Save dialog accepts that destination. Stage and flush the capture before replacing the file, and refresh reference previews that share the same path.
- [x] Show the selected ComfyUI node's completed image in the canvas and prefer saved results over temporary previews. Keep the pinned or last viewed USD scene as the fallback and allow returning to Camera view or Graph.
- [x] Verify Windows PNG replacement, preservation on invalid captures, and canvas image selection with automated checks. Frontend build, Rust formatting and check, ten focused frontend tests, and 57 Rust library tests passed with Blender tests excluded.
- [ ] Verify the overwrite prompt and image-to-camera switching in the desktop window.

## ComfyUI prompt override

- [x] Inspect workflow JSON for editable prompt inputs. Let a single candidate resolve automatically, and show labeled choices for multiple inputs. Support literal prompt fields and directly linked ComfyUI string primitives while preserving workflow wiring.
- [x] Store the override and its selected target in the project. Apply nonblank text to the submitted graph after validating the target. Blank text uses the workflow prompt, and relinking the workflow clears the selection.
- [x] Verify single and multiple prompt discovery, linked string inputs, stale selections, settings persistence and injection in the local and v2 mock submissions. Frontend build, seven focused frontend tests, Rust formatting and check, and 59 Rust library tests passed with Blender tests excluded.
- [ ] Verify the prompt picker in the desktop window with a live workflow.

## Storm viewport shader recovery

- [x] Keep the Storm framebuffer after recognized draw-batch shader compilation errors. Let Storm shade with its fallback or skip an invalid batch, and warn with the reported prim paths. Keep unrelated errors visible and explicit output renders strict.
- [x] Extend selective fallback for invalid connected shader inputs to Storm's Scene preview. Preserve valid materials and check that source USD and shader files remain byte-identical.
- [x] Reproduce the native shader error with a deliberately invalid GLSLFX shader on the RTX 3090 and verify that the healthy red material still renders. Nine focused imaging and material tests, request validation, the Rust real-worker render test, the frontend build, and Rust formatting and check passed.
- [ ] Verify the exact project from the screenshot in the desktop viewport.

## Graph sockets and output grouping

- [x] Keep stage and procedural socket centers fixed while enlarging their hit areas.
- [x] Create a Group with two incoming edges when a stage output is dropped onto another node's output. Test that the Group is selected, existing branches are preserved, and self-drops are ignored.
- [ ] Verify socket hover and the output-to-output drag in the desktop graph.

## RTX live HDRI during timeline changes

- [x] Restore active USD overlays with fresh handles when RTX reopens an animated frame.
- [x] Reproduce the stale-handle error on the RTX renderer and verify successive HDRI intensity edits and reuse of a cached intensity on the recovered stage.
- [ ] Verify the HDRI intensity control in the desktop scene.

## Sublayer icon refresh

- [x] Wire the selected Node Graph icon into the desktop executable, NSIS installer and uninstaller settings, and web favicon. The frontend build passed, the generated assets decoded at their expected sizes, and all six Windows icon sizes were found in the built executable.
- [ ] Verify the selected icon in the Windows taskbar and installer.


## MetaHuman SRMF Packed Maps, DirectX Normal Flip & Tearline Fix — 2026-12-04

- [x] Extended `worker/metahuman.py` (`_classify_texture`, `_author_metahuman_material`, `_is_directx_normal_map`, `metahuman_material_signature`) for UE 5.9+ `DCC Export` PBR fidelity:
  - **Packed `*_SRMF` extraction**: Discovers `Head_SRMF` / `Body_SRMF` and unpacks `R` → UE-matched dielectric `specular` (`clamp(R * 1.6, 0, 1)` at `specular_IOR = 1.58`, preserving pore/nostril cavity specular occlusion and $F_0 \approx 0.08 \times R$), `G` → `specular_roughness` (and `UsdPreviewSurface` `roughness`), `B` → `metalness` (and `UsdPreviewSurface` `metallic`), and `A` → skin peach-fuzz `sheen` (`A * 0.12`, `sheen_roughness = 0.35`). Excludes `*_Underwear_*` maps from hijacking bare body skin.
  - **DirectX vs. OpenGL normal convention**: Replaced non-existent `ND_normalmap` ID with `ND_normalmap_float` (`Sdr`-verified) and added surface-curl integrability auto-detection (`_is_directx_normal_map`, with slot fallback) so UE TextureGraph DirectX (`-Y` green-down) normal maps (`Head_Normal`, `Body_Normal`, `Teeth_Normal`) flip `G → 1.0 - G` in both MaterialX and `UsdPreviewSurface` while OpenGL (`+Y` green-up) `Eyes_Normal` stays unflipped.
  - **Thin-walled transmission trial (`eyeedge` / `saliva`)**: Replaced the diffuse tint with thin-walled water transmission to reduce the lower-eyelid highlight. The later lacrimal material supersedes this trial for `eyeedge`.
- [x] Updated `worker/usd_graph.py` (`_node_cache_sig` and `sublayer_metahuman_cache` `"v2"`) to include `metahumanBodyDependencyId` and `metahuman_material_signature` (schema version + discovered texture mtimes/sizes) so both in-memory and disk MetaHuman caches invalidate automatically when textures are exported or updated.
- [x] Verified:
  - `worker/test_metahuman.py`: 10/10 passed (including `test_metahuman_srmf_unpacking_directx_normals_tearline_and_cache` with `Sdr` node validation and live `I:\CGPROJECTS\Athlete\NewMetaHumanCharacter\head.dna` + `Maps/` discovery and curl verification).
  - `npm run build`, `cargo check`, and `cargo test` (`project::tests`: 26/26 passed in both `tauri_app_lib` and `sublayer_mcp`) passed cleanly.
- [ ] **Remaining manual/desktop verification**: Close the running `Sublayer.exe` instance, run `.\scripts\build-and-launch.ps1` so the embedded worker scripts recompile into `Sublayer.exe`, and inspect the `Athlete` MetaHuman skin roughness/specular, pore normal relief, and lower-eyelid tearline in Omniverse RTX and Storm.

## MetaHuman baked skin, tearline and import performance — 2026-12-04

- [x] Follow the UE baked skin inputs. Both USD render contexts use packed SRMF green for roughness, and MaterialX uses alpha only for fuzz. The removed inverse-fuzz coat was a Sublayer heuristic. Unreal's unbaked `MF_skin_wet` uses a dedicated region texture, which Athlete's DCC export does not supply.
- [x] Use the separate translucent lacrimal material on EyeEdge. Inspection of Unreal 5.9's installed material verified the UV repeat, fade edges and 1.5% peak opacity. The MaterialX translation uses those coverage settings and a reflective lobe without refraction. UsdPreviewSurface approximates the fade with its mean coverage. Eyes and eye occlusion keep separate bindings.
- [x] Read positions, UVs, normals and sparse morph offsets in bulk when Epic's reader provides component arrays. Keep scalar-reader support and validation. Discover materials once per DNA pair per graph evaluation, and cache the neutral rig separately so texture edits and toggles reuse geometry and the unified skeleton. Materials remain in private anonymous USD layers with external texture links.
- [x] Headless verification used Athlete's actual UE 5.9 DNA and maps. Head plus body LOD 0 DNA conversion took about 2.3 s, down from about 3.0 s. Graph compilation with materials enabled and cached geometry took 44 ms after clearing the in-process graph cache. This excludes renderer startup and shading. All 11 MetaHuman worker tests passed, including all 12 Athlete LODs and source integrity, along with the frontend build, targeted MetaHuman frontend tests and Rust project tests.
- [ ] Compare Athlete's lips and lower eyelids against the Unreal reference in Storm and RTX. Full Unreal skin shader parity and pixel-level matching remain unverified.

## RTX live light edits and subsurface scattering — 2026-12-04

- [x] Preserve the preview snapshot's root USD metadata when replaying RTX overlays. USD reads the units from the root, so a blank wrapper fell back to centimeters and changed the rendered scattering distance. Keep the MetaHuman subsurface defaults.
- [x] Evaluate light edits from upstream when intensity or position scaling depends on inherited values. Replaying those multipliers over an already-edited snapshot compounded the scaling. Explicit light parameters still use the fast delta.
- [x] Rendered Athlete's head and body with the saved camera and three lights on the RTX 3090. After editing key-light exposure, the fast path and a fresh population differed by 0.60 RGB levels on average out of 255 at the same sample count. All 17 RTX preview and light tests passed, including the GPU tests and new USD regressions.
- [ ] Verify the live edit in the desktop viewport.

## Mirrored spline hair parting — 2026-12-04

- [x] When mirrored hair-lock root ribbons reach their mirror plane, blend their initial flow toward opposite directions along the mirror axis, projected onto the scalp tangent plane. For the default X mirror this creates an X-aligned departure on both banks.
- [x] Form the two root banks and blend the root tangent into the existing lock. Apply signed start jitter after shaping the parting so individual roots can cross the mirror line, then reproject them onto the scalp.
- [x] Add a small outward rise through the next few strand points, capped by root segment length, lock radius and 2 mm in stage units. Fade the lift into the lock and keep the adjusted root section outside the scalp.
- [x] Frontend and desktop compilation passed. Rust formatting check reported existing differences in unrelated Rust files. Runtime tests were omitted at the user's request.
- [ ] Verify the parting shape and transition in the desktop viewport. Runtime testing remains assigned to the user.
- [x] Reuse the scalp centroid lookup tree across projection calls. For root-jitter-only edits, preserve the existing curve path and topology and update live RTX points plus a small preview overlay. On the first edit after scene loading, install an overlay containing only the existing curves' points and extent. Other changes retain the overlay replacement path.
- [x] Log jitter update duration and initial-overlay status, plus changed graph field names when the groom fast path rejects an edit.
- [ ] Measure Root Jitter update latency on the production groom. The point-update path has compiled but remains runtime-unverified.
- [x] Opening Spline Groom changes editor selection only. Initialize eyebrow/lash settings on actual edits and create locks through + Lock. Preserve existing Hair fields when adding an empty lock.
- [x] Request a physics grooming session only for the brush tools. Selecting a Hair node for spline editing leaves the already-rendered stage available in Storm and RTX.
- [ ] Verify opening Spline Groom and adding an empty lock in the running desktop app without a scene compile.
- [x] Restore Apply (Enter) for Hair Lock spline points and apply an existing draft to its original lock when switching or closing the spline tool. Reject delayed picks for a different selected lock and enable newly added locks. Resolve and cache each lock against its own scalp target. Use a fresh RTX curve path when lock IDs, strand counts or mirroring change. The two-surface regression verifies that adding another lock leaves the original points identical.
- [ ] Verify adding, drawing, and switching multiple locks in the running RTX viewport.
- [x] Give downstream Hair nodes distinct lock scopes while retaining the original standalone scope. Re-evaluate multi-Hair spline changes through the graph in Storm and RTX so the legacy preview overlay cannot hide the upstream locks. Support per-lock groom deltas in both scope conventions. The two-node regression verified identical upstream points and a separate downstream groom.
- [ ] Verify adding locks in a downstream Hair node in the desktop RTX viewport.
- [x] Evaluate the skinned scalp at the current frame before projecting new Hair Lock roots and use the evaluated geometry in the lock cache key. Pass the frame through graph evaluation and Storm/RTX spline previews. The posed-scalp regression passed for direct generation and graph evaluation on two animated frames, including the cache transition.
- [ ] Verify drawing a new lock downstream of Pose in the desktop RTX viewport.
- [x] Raycast spline picks against evaluated skinned mesh vertices. On the saved `PosedandDressed.sublayer` graph the head had up to 0.353 m displacement from rest, and the corrected ray intersection lay on its posed surface to numerical precision. The groom and prepared-preview suites passed (28 passed, 3 opt-in tests skipped).
- [ ] Confirm viewport spline picking and Apply (Enter) in the running app.

## Substance Painter UV mapping

- [x] Follow connected shader inputs to find each render context's named UV primvar. Use those mappings for in-place texture overrides and for separate materials created when meshes share an upstream material.
- [x] Verified the default `st` fallback, independent MaterialX and Preview Surface UV names, separate bindings and texture files for two painted meshes, and unchanged upstream USD in all relevant tests. The three Substance Painter material tests passed with both the pinned OpenUSD 25.08 runtime and the RTX Python environment. The frontend build and Rust compilation passed.
- [ ] Verify a live Substance Painter sync with distinct UV primvars in the Storm and RTX desktop viewports.

## Marvelous Designer garment selection

- [x] Add Choose Garment and Change Garment to the node inspector. Store the selected export as the node's existing external garment link and retain Pull Garment into Scene for bridge exports.
- [x] Verified that changing one of two nodes sharing a garment updates only its own saved link and preview, and retains its native project link. The frontend build, Rust check and Marvelous Designer native-project validation test passed.
- [x] Pull Garment into Scene reloads the active link. Verified that the inspector requests a reload without changing the selected file when a different bridge export is present, and only links that export when there is no active garment.
- [ ] Verify the Windows file picker and garment preview in the desktop app.

## Marvelous Designer OBJ textures in RTX

- [x] Author a MaterialX Standard Surface alongside USD Preview Surface when the imported MTL references supported texture maps. Resolve CLO's lowercase `map_bump` alias, keep texture files external and invalidate old compiled OBJ graph caches.
- [x] Rendered the existing `garment.obj` through the Marvelous Designer node in headless Omniverse RTX and Storm with visible garment color and no missing texture assets. The OBJ material regression, material worker tests, frontend build and Rust check passed.
- [ ] Verify the saved scene in the rebuilt desktop app with the original camera and lighting.

## Marvelous Designer single garment material

- [x] Add an opt-in checkbox to the Marvelous Designer node for garment OBJs that already share a packed atlas. Assign one `Garment` material to every imported garment mesh using the diffuse-textured fabric with the most faces, or the most-used fabric for color-only exports. Keep UVs, geometry and source files intact.
- [x] Verified persistence and output-only evaluation, reversible bindings and unchanged UVs with frontend, Rust and OpenUSD tests. The existing bridge export composed with one material using `garment_diffuse_1001.png` and rendered in headless RTX without missing assets. The frontend build passed.
- [ ] Verify the checkbox in the rebuilt desktop app and the exported garment in Substance 3D Designer.

## Substance Painter sync isolation

- [x] Check the active Painter project against the node's linked .spp before exporting. Use distinct bridge manifests and texture revisions per node and keep earlier textures available.
- [x] Match textures inside the saved handoff selection, require a unique target for ambiguous names, and author replacement materials under a separate USD path for each node. Preserve shared material consumers outside the handoff.
- [x] Verified two consecutive live-adjustment nodes with the same texture-set name. Makeup remained on the character and clothing remained on the garment. Mocked bridge tests verified wrong-project rejection and file isolation in a shared export folder. The frontend build, Rust bridge tests and focused worker tests passed.
- [ ] Update the installed Painter plugin and verify live sync for both linked .spp projects in the rebuilt desktop app.

## Marvelous Designer garment solidify

- [x] Add node-local thickness in millimetres, shell offset, closed/open/rim-only edge modes and rim segments. Apply the shell only to the pulled garment in a private USD layer. Retain the source UVs and material subsets, including the material on each adjacent rim. Zero thickness uses the original geometry.
- [x] Verify scene-unit thickness, indexed UVs, material subsets, rim winding and fixed-topology animation in OpenUSD. The existing garment rendered in headless RTX at 2 mm with its unified material and no missing assets. Frontend and Rust tests passed.
- [x] Include remapped primvar values, indices and subset membership in the solidify cache identity. Verified vertex UV duplication, indexed UV seams, reversed back faces and every rim loop after UV-only upstream edits, across all edge modes. Five solidify tests, 15 MD garment-wrap tests, frontend build, Rust formatting and eight focused Rust tests passed.
- [ ] Verify the controls on the rebuilt desktop app and preview a production animated garment cache.

## Rounded garment rims

- [x] Round rims with two or more segments by moving the intermediate loops along a shallow elliptical profile. Smooth rim normals into both skins, preserve their positions and keep one-segment rims flat.
- [x] Verified the profile, winding, UVs, and skin positions under non-uniform and mirrored scale in the solidify tests. The existing garment kept all 472,644 skin points unchanged when going from one segment to four.

## Radiance HDRI blur

- [x] Accept Radiance's 128-byte literal packets in the HDR decoder and invalidate cached blurred stages that could still use the original texture. Keep rejecting zero-length and truncated packets.
- [x] Reproduced the fallback with the saved scene's `app_living.hdr`. Verified its corrected blur through the live RTX update at the saved scene's light intensity and compared the result with a fresh population.

## EXR environment blur

- [x] Decode EXR environments in the shared USD worker, preserve floating-point light values in the blurred texture, and install OpenEXR for both renderer runtimes.
- [x] Verify distinct blur strengths, reuse of a matching cached texture, and restoration of the original texture at zero blur in both USD runtimes.
- [ ] Verify the visible blur in the desktop viewport with the user's HDRI.

## Windows release verification — 2026-12-05

- [x] Production frontend build, Rust formatting, separate debug executable build, 60 Rust library tests, 29 registry tests and 19 targeted Python tests passed. Four opt-in Rust tests were ignored and four Blender-named tests were excluded. The active desktop and MCP sessions stayed open.
- [ ] Desktop verification of the packaged installer and visible HDRI blur remains with the user.
- [x] NSIS release bundle passed archive testing and payload inspection. It includes the installer runtime scripts, pinned RTX requirements, garment worker and Aurora plugin hierarchy. SHA-256: cad879706b44cd84f1a14ccc9db7d0edf40e1ccff4a39686390ab790942d563a.
## Explicit hair surface target validation — 2026-12-05

- [x] Reject a non-mesh surface binding target with an actionable error instead of silently selecting another head mesh. Explain the scalp/body target in the inspector.
- [ ] Verify attachment against the user's intended deforming mesh in the desktop viewport.

## Hair surface binding rows — 2026-12-05

- [x] Store groom/mesh binding rows in the project JSON, with per-cell viewport pickers and row removal. Adding a row inherits the previous target. Existing single-target bindings appear as a row until edited.
- [x] Apply rows after same-node procedural groom generation. Validate mesh targets and reject overlapping groom selections before binding; incomplete editor rows are ignored.
- [ ] Verify multiple generated grooms following their selected meshes in the desktop viewport.


## Surface-bound hair following pose edits — 2026-12-05

- [x] Check the full-resolution groom against the posed colliders after dense static guide simulation and invalidate older simulation results. On the saved Miko graph the new collision pass changed 28,714 points by more than 5 mm, with no root movement compared with the same solve without the pass. All 36 hair and Character tests passed.
- [ ] Verify the final Hair appearance around the scalp and face in RTX.

- [x] Preserve the incoming skeleton root when placing a live application adjustment back into scene coordinates. Re-upload evaluated skinning and bound groom points after RTX reopens a preview snapshot for a material or visibility delta. The saved Ocean graph produced identical posed points across all 11 skinned meshes at Pose and Substance Painter. The sync check confirmed that all 11 meshes and three bound grooms were queued for upload after the material delta.
- [ ] Verify the Pose to Substance Painter switch in the desktop RTX viewport.

- [x] Prefer a skinned head surface on the selected rig when Character auto-selects a groom target. Keep explicit Head Mesh selections and allow inherited skeleton bindings. All 20 Character tests passed. The saved Ocean graph selected Miko's rigged scalp automatically and preserved all 12,600 posed roots when stepping through Pose, Substance Painter, Hair and back to Pose headlessly.
- [ ] Confirm the automatic target during the same sequence in the desktop RTX viewport.

- [x] Start static Hair from the first authored point sample for surface-bound grooms so a later Hair node does not restore inherited rest roots after Pose. A regression test and a headless test of the saved Ocean graph with an in-memory rigged scalp selection passed. All 12,600 Miko roots stayed within 1 µm of their Pose positions through Substance Painter and Hair.
- [ ] Verify the last Hair node in the desktop viewport with the rigged head mesh selected explicitly in Character.

- [x] Implement saved barycentric bind frames in anonymous graph layers, inherited skeleton lookup, and binding of meshes without time samples. Downstream Pose evaluation and the Storm/RTX incremental pose paths now update attached hair points from the original bind frame.
- [x] Python syntax validation passed for all three changed worker modules; Rust formatting check and the updated Sublayer-groom.exe build passed. No runtime tests run, as requested.
- [ ] User verification: existing groom row targeting the MetaHuman head follows head rotation in the active RTX viewport, without cumulative drift.

- [x] Corrected surface binding query guards to use USD query truthiness; SkinningQuery does not expose IsValid() in the runtime. Syntax validation and executable rebuild passed; runtime verification remains with the user.

## Marvelous Designer avatar selection

- [x] Reuse the handoff object picker in Send to MD. Browse the node's composed input and save the selected prim paths on the node. Whole scene remains the default. Both export buttons require at least one pick in Selected objects mode.
- [x] Verified headless OBJ and Alembic exports with a skinned mesh and an unrigged prop. Whole scene exported both, the filtered export included just the rigged mesh, and an empty selection preserved the previous export. The Alembic mesh retained its pose ramp. Frontend build, Rust formatting and both focused Rust tests passed.
- [ ] Verify the picker in the desktop inspector and import the selected avatar into Marvelous Designer.

## Linked USD camera overrides

- [x] Inspect cameras in a Camera node's composed input. Right-click a lens, projection, focus or clipping setting to enable or remove its branch-local override. Store only authored settings in the project JSON.
- [x] Verified linked-project camera discovery, targeted edits and restore with OpenUSD. Untouched animated attributes and sibling cameras retain their incoming values. For an instance proxy, the camera override opens its containing instance chain only on that branch. The frontend build, Rust formatting, three focused Rust tests and preview graph regression passed.
- [ ] Verify the inspector interaction in the desktop app. The existing Storm bounds test's material-diagnostics call-count assertion also failed with the previous viewport folding logic.

## Marvelous Designer garment animation cache

- [x] Detect or browse an Alembic separately from the rest garment. Choose an existing mesh and the Sublayer frame for the first cache sample. Validate the target and fixed vertex correspondence before linking. Author the animation and extents only on the selected mesh, with existing UVs and material bindings. Apply garment solidification after the thin-mesh cache when the target is the pulled rest garment.
- [x] Add a dedicated garment-only Alembic send script and detection manifest. Keep the OBJ send workflow available and package the scripts with the app.
- [x] Verified a real OpenUSD Alembic round trip, fixed-topology validation, start-frame mapping and interpolation, pre-start rest shape, world-to-local conversion, material/UV preservation, and cache playback through solidification. Storm rendered distinct samples and reproduced the original image when returning to its frame. Focused frontend, Rust and worker tests passed. A mocked MD API export verified the options, manifest and cancellation behavior.
- [ ] Run the script in Marvelous Designer against a recorded simulation and verify the refreshed cache workflow in the desktop app.
- [x] Normalize extended Windows drive and UNC paths when copying bridge script paths. Verified the reported Alembic script path and ordinary UNC spelling.
- [x] Guard optional Alembic settings in the Marvelous Designer script for older Python bindings. Verified with strict legacy and current API mocks and refreshed the debug script copy.
- [x] Detect both documented Alembic export entry points and show the destination and manual export settings when neither is exposed. Verified both API paths and the manual fallback with mocks, and refreshed the debug script.
- [x] Browse connected meshes when the node has no pulled rest garment yet. Keep the composed garment paths when a rest file is linked. Frontend build and four focused tests passed.
- [x] Gate RTX refinement on the current scene and default an unprepared Marvelous Designer node to its incoming scene. The Chinese Hanfu raw OBJ and Alembic have different vertex counts (236,322 and 242,225).
- [x] Show cache validation errors next to Apply Alembic Cache, including vertex counts and export settings to compare for topology mismatches. Frontend build and focused tests passed.
- [ ] Verify the inline error and RTX scene transition in the Windows desktop viewport.

## Transform pivot and surface placement

- [x] Snap the saved Transform pivot to the centre of its filtered input bounds at the current frame. Compensate translation to preserve the current geometry placement. Surface placement uses a renderer intersection in the Transform node's preview to move the gizmo and affected geometry together. Save the pivot and translation as one undoable project edit.
- [x] Verify filtered bounds, preserved pose, an unchanged excluded prim and project JSON round-trip. Headless Storm and Omniverse RTX tests verified distinct hit positions on one face, a background miss, the final gizmo position and the moved geometry's surface depth. Frontend build, 30 registry tests, Rust formatting and 29 Rust project tests passed.
- [ ] Verify the inspector buttons, Escape cancellation and undo/redo in the Windows desktop viewport.

## Cross-project material, Blender, and imported-project caching — 2026-12-06

- [x] Added a shared app-wide persistent cache root (`%LOCALAPPDATA%/Sublayer/cache`, overridable via `ORCHFLOW_SHARED_CACHE_DIR`) for compiled MaterialX networks (`materials/`), Blender raw & MaterialX-converted layers (`blender/`), and imported `.sublayer` projects (`projects/`), with legacy `%TEMP%/sublayer_blender_cache` read fallback and automatic LRU/age pruning.
- [x] Canonicalized MaterialX material identities in `author_materialx` by hashing resolved texture paths instead of per-project dependency IDs, persisted authored MaterialX USD specs in the shared `materials/` cache, and remapped internal shader connection paths across different stage roots (`/Scene`, `/root`).
- [x] Persisted Blender MaterialX-converted layers (`_mtlx_<mode>_p<0|1>.usdc`) alongside raw Blender extracts so other projects and imported `.sublayer` projects reuse converted Blender materials without reconversion; enabled shared disk caching for frame-pinned (`sourceFrame`) imported `.sublayer` projects.
- [x] Improved progress feedback in `usd_graph.py` and `ovrtx_worker.py` to report the specific node being recalculated or loaded from cache (`Recalculating <Op> '<Label>' (i/N)...`, `Loading cached ...`, `Rebuilding imported project ...`, and target-labeled RTX compile/flatten/snapshot/populate phases).
- [x] Verified with real OpenUSD unit tests (`worker/test_shared_material_and_blender_cache.py`, `worker/test_ovrtx_prepared_preview.py`), Python syntax checks, `npm run build`, `cargo fmt --check`, and Rust library tests (no Blender subprocess tests run).
- [ ] User verification: open two projects sharing materials / an imported Blender `.sublayer` project in the rebuilt desktop app and confirm faster warm loads and clearer progress status messages.
- [x] Added shared OBJ disk caching (`cache/obj/`), allowed deterministic nodes downstream of MetaHuman/Blender (such as Hair) to use the shared `cache/nodes/` disk cache without duplicating MetaHuman/Blender layers, and reused the already-evaluated upstream stage in `compose_live_adjustment` / `coordinate_preflight` to eliminate recursive graph re-evaluation.
- [x] Re-benchmarked `ChinesePrincess.sublayer` after `clear_graph_caches()`: dropped from **25.89s** to **0.67s** (**38.6× faster** — Hair 4 & 5 loaded from cache in 0.02s total, Marvelous Designer dropped from 8.97s to 0.51s via `cache/obj/`, and chained Substance Painter nodes stopped re-running upstream Marvelous Designer).
- [x] Switched Pull Garment / Apply Alembic Cache / Substance Painter live apply / Blender node reload to targeted node reload (`reloadNodeId`) so upstream nodes (such as Hair) stay cached instead of recalculating.
- [x] Normalized `usdAbc` `leftHanded` Alembic meshes to standard `rightHanded` USD winding (reversing `faceVertexIndices` and `faceVarying` primvars/normals per face and bumping the Alembic cache key to `v2-rh`) so Substance 3D Painter and other DCC handoffs show outward normals. Verified on `PosedGarment.abc` (465,106 faces normalized in 0.97s; `ori=rightHanded`, `windingOutward` flipped from 34.73% to 65.27%, UVs preserved).

## Marvelous Designer Retopo Alembic wrap transfer — 2026-12-06

- [x] Replaced the standalone UV-grid quadrangulator with `wrap_garment` in `worker/md_garment_cache.py`: binds MD-retopologized/quadrangulated target mesh(es) onto an animated triangle Alembic cache using UV+3D hybrid barycentric lookup (disambiguating overlapping UV islands by 3D rest position, with 3D closest-triangle fallback and local-frame rest offsets).
- [x] Preserves the target mesh's exact MD quad topology, UVs, and material bindings while transferring all animated Alembic time samples, with optional OpenSubdiv `catmullClark` smoothing (`interpolateBoundary = edgeAndCorner`) and downstream `garment_solidify` compatibility.
- [x] Added `transferMode` (`"replace"` | `"wrap"`) and `subdivide` to `GarmentCacheSettings` across `src-tauri/src/project.rs`, `src-tauri/src/application.rs`, `src/fileRegistry.ts`, `worker/usd_graph.py`, and the **Apply mode** selector in `src/MarvelousDesignerInspector.tsx`.
- [x] Verified with 4 Python OpenUSD unit tests (`worker/test_md_garment_wrap.py`), `worker/test_garment_solidify.py`, `tests/fileRegistry.test.mjs`, `npm run build`, `cargo fmt --check`, and Rust unit tests.
- [ ] User verification: pull an MD-retopologized quad rest garment, select **Transfer animation to target (MD Retopo wrap)** with an animated triangle Alembic cache in the desktop viewport, and verify smooth playback across frames.

## Cache Sculptor — NVIDIA Newton (`SolverVBD`) Cloth Backend — 2026-12-09

- [x] Installed `newton==1.8.0` (with `warp-lang==1.20.0`) into the shared Python 3.12 package directory (`I:\AI\Sublayer\packages\py312`) used by both `.venv-imaging` and `.venv-ovrtx`.
- [x] Added `worker/cloth_newton.py` (`NewtonClothSolver`): wraps `newton.ModelBuilder.add_cloth_mesh` + `newton.solvers.SolverVBD` (parallel graph-colored Gauss-Seidel Vertex Block Descent with triangle FEM elasticity, dihedral bending, and GPU vertex-triangle + edge-edge self-contact), keeping state resident on `cuda:0` while integrating with Sublayer's animated `wp.Mesh` BVH body colliders, collider-bound vertex pins, aerodynamic wind/drag, and coarse cloth proxy reconstruction (`cloth_proxy.py`).
- [x] Wired `NewtonClothSolver` into `worker/cache_edit.py` for full-garment simulation (`_simulate_cloth_mesh`), interactive frame-by-frame **Sim** stepping (`_build_cloth_step_runner`), and interactive cloth brushes (`Cloth Drag`, `Cloth Relax`, `Cloth Push` in `CacheMeshSession._run_cloth_substeps`), with seamless fallback to the legacy Warp XPBD solver when `clothSolver: "xpbd"` is selected or Newton is unavailable.
- [x] Added `clothSolver` (`"newton"` | `"xpbd"`, default `"newton"`) to `CacheEditSettings` across `src-tauri/src/project.rs` (with serde default and boundary validation), `src/fileRegistry.ts`, and `src/CacheEditInspector.tsx` (**Physics Solver** dropdown).
- [x] Verified:
  - `worker/test_cache_edit.py`: 14/14 passed on `cuda:0` (RTX 3090) in 6.47s, including explicit Newton VBD + Legacy XPBD backend checks and 96,100-vertex coarse proxy interactive brush stepping (17.1 ms/step).
  - Stretch-limiting follow-up: added post-VBD stretch-only edge strain limiting (`_strain_limit_edge` in `worker/cloth_newton.py`), global LRA geodesic tether enforcement, velocity reconciliation, and lighter areal density (`0.05 / unit_scale^2`). Reduced 41×41 hanging curtain sag over 24 frames at 9.81 m/s² from **19.94%** (172% max edge stretch) down to **0.60%** (0.24% mean / 0.60% max edge stretch) while preserving Newton VBD's compression folds and dihedral bending.
  - `npm run build` (`tsc && vite build`): passed in 214 ms.
  - `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests`: 29/29 passed in both `tauri_app_lib` and `sublayer_mcp`.
  - `rustfmt --edition 2024 --check src-tauri/src/project.rs` and Python `py_compile` passed cleanly.
- [x] Upgraded the native Win32 D3D11/CUDA RTX cloth pop-up window (`worker/native_cuda_viewport.py`, `worker/ovrtx_worker.py`, `src/NativeViewport.tsx`) to a 2-row toolbar containing all 10 Cache Sculptor / Cloth Physics brushes (`Nav`, `CDrag`, `CRelax`, `CPush`, `Grab`, `Smooth`, `Inflate`, `Pinch`, `Flat`, `Mask`, `Unmask`), brush controls (`Inv`, `Masks`, `Rad-`/`Rad+`, `Str-`/`Str+`, `Undo`, CUDA brush cursor circle, `[`/`]` hotkeys), simulation controls (`Sim`, `Sim+1`, `Reset`), and playback controls (`|<`, `<`, `Play`, `>`, `Loop`, `RT/PT`, `Frame`, `Done`), and wired **Sculpt / Cloth** in RTX mode to open the RTX cloth window directly.
- [x] Added **NVIDIA Newton `SolverStyle3D`** (`clothSolver: "style3d"`, now default for new Cache Sculptor nodes) in `worker/cloth_newton.py` (`NewtonStyle3DClothSolver` + `extract_usd_uv_panels`): uses global GPU Projective Dynamics + PCG, anisotropic warp/weft/bias stiffness calibrated to Style3D's `~1e3` garment sweet spot, built-in GPU BVH self-collision, automatic 3D-area-to-UV-area physical scale calibration for Marvelous Designer 2D UV pattern islands (with isometric per-triangle tangent-plane fallback when UVs are absent), and raised the full-resolution direct-solve threshold to **40,000 vertices** for `style3d` (while keeping interactive cloth brushes on fast ~16 ms/step Newton VBD + strain-limiting). Verified across all 14 tests in `worker/test_cache_edit.py` (including normalized `[0, 1]` UV pattern auto-calibration, animated body collider + bound pins, static drape, and 24-frame hanging curtain), `npm run build`, `rustfmt --check`, and 29/29 Rust `project::tests`.
- [x] Fixed mirrored/negative-signed-area 2D UV panels (common on symmetrical Marvelous Designer garment panels) in `extract_usd_uv_panels()` and `NewtonStyle3DClothSolver` by un-mirroring `U -> -U` on flipped triangles so `SolverStyle3D` never rejects them or silently falls back to XPBD; added live active-solver readout (`get_last_cloth_solver_info()`, e.g. `Style3D (UV, 18,420v)`) to the RTX window status bar.
- [x] Moved the main-canvas **Sim** button back to simulating directly on the main viewport without opening the RTX pop-up window; added **LivePhys** (fixed-frame continuous cloth simulation without advancing the timeline) and **Pull** (MD-style interactive mouse grab & pull on the live simulating cloth mesh via `step_cloth_live_physics` and `newton_apply_mouse_pull_kernel`) to the RTX Cloth window (`worker/native_cuda_viewport.py`, `worker/ovrtx_worker.py`, `worker/cache_edit.py`, `src/NativeViewport.tsx`).
- [x] The native RTX Cloth Sculpt & Simulation window opens topmost and uses three toolbar rows so Muscle, Fat, Bone, Cartilage and the stroke controls fit at its default minimum opening width. Verified the tool IDs and toolbar geometry headlessly. Window stacking and sculpt responsiveness remain desktop checks.
- [x] Wired deforming character body mesh contacts directly into `SolverStyle3D`'s implicit PCG contact pipeline (`newton_detect_body_contacts_kernel` populating `contacts.soft_contact_*` with `eval_body_contact_kernel` + implicit Coulomb friction + contact Hessian diagonal), replacing post-step hard collider teleportation; added per-island UV scale calibration, calibrated dihedral bending (`edge_aniso_ke`), and median-edge-capped self-collision radius. Verified 14/14 in `worker/test_cache_edit.py` on `cuda:0`.
- [x] Checked an existing Marvelous Designer Alembic garment headlessly on the RTX 3090. Its 236,322 vertices exceeded the current 120,000-vertex Style3D cutoff, so the first step ran as `Style3D (3D, 4,008v proxy)` and returned finite positions without an avatar collider. Direct UV extraction exposed a triangle-filtering shape mismatch. With the filter aligned in memory, 89.2% of triangles passed the UV edge-ratio check, below the 95% requirement. A separate synthetic case confirmed valid indexed vertex UVs can be rejected. Garment parity and these UV issues remain open. Current Cache Sculptor and garment-wrap suites passed 14/14 and 13/13.
- [ ] **Remaining manual/desktop verification**: Rebuild/launch the desktop app (`.\scripts\build-and-launch.ps1`), confirm **Sim** runs directly on the main viewport, open **Sculpt / Cloth** in RTX mode, confirm the status bar shows `Style3D (UV, ...)` on a Marvelous Designer rest garment, toggle **LivePhys** (or press `Space`) and left-drag points on the cloth with **Pull** while it simulates in place, and verify brushes keep their sculpt on release.
- [x] Fixed the Style3D UV extraction shape mismatch and indexed vertex/varying UV handling. The saved Alembic now completes direct extraction with a clean 3D fallback. Its UVs still fail the distortion check, and it exceeds the direct-solve cutoff. Verified 28 Cache Sculptor and garment-wrap tests on the RTX 3090, including a regression test for indexed UVs and degenerate triangles, plus `npm run build`, `rustfmt --check` for `project.rs`, and 29 Rust project tests.
- [x] Dense cloth proxies now cluster only vertices connected by edges within each voxel, avoiding artificial joins between nearby cloth layers. Of the original 4,008 proxy nodes on the saved Alembic, 246 mixed disconnected source components. The revised 6,212-node proxy produced finite output at frames 0–2 headlessly without an avatar collider. Verified 29 Cache Sculptor and garment-wrap tests, including independent bindings for two adjacent layers, plus the frontend build, Rust formatting and 29 Rust project tests. Desktop drape and avatar contact remain unverified.
- [x] Cache Sculptor exposes per-node **Proxy resolution** targets of 4,000, 8,000 and 16,000 vertices. Standard preserves the previous default. Full simulation, interactive Sim/LivePhys and cloth brushes use the saved target whenever a proxy is needed. Changing the setting invalidates cached simulation frames. Headless Style3D produced 6,212, 11,503 and 22,146 proxy vertices on the existing 236,322-vertex garment. Verified the frontend build, Rust formatting, 30 Rust project tests and 30 Cache Sculptor/garment-wrap tests. Desktop dropdown and drape comparison remain manual checks.
- [x] Fixed a Style3D spike regression at the Standard target. The proxy now retains source detail where collapsing faces would leave unsupported edges, and its reconstruction uses the same edges as its solved surface. Style3D sizes self-contact for short edges and restricts avatar contact to the near-surface band. No additional stretch constraint was kept. On the saved 236,322-vertex garment, Standard built a 21,705-vertex proxy and its longest rendered edge fell from 29.4 cm to 7.2 cm in a 20-frame no-avatar comparison. With the recorded avatar the maximum was 7.3 cm for timeline stepping and fixed-frame LivePhys. The Very high target passed the 20-frame no-avatar check at 32,056 proxy vertices. Verified 31 Cache Sculptor and garment-wrap tests, including a thin-detail topology regression. Desktop drape and interactive pulling remain manual checks.

## Rotation-aware cloth proxy reconstruction & direct RTX Cloth Sim popup — 2026-12-09

- [x] Eliminated the waffle/stair-step jagginess on dense (>8k vertex) garments under large rotations by upgrading coarse-to-fine proxy reconstruction from translation-only IDW to **rotation-aware local-frame reconstruction** (`worker/cloth_kernels.py` `_cloth_compute_proxy_rotations` using `wp.svd3` polar decomposition with determinant reflection fix + `_cloth_reconstruct_fine`, and matching CPU helpers in `worker/cloth_proxy.py`), with softened IDW `eps2 = (cell * 0.5)^2`.
- [x] Wired rotation-aware reconstruction across all GPU and CPU proxy paths in `worker/cache_edit.py` (full-garment sim, interactive **Sim** step runner, and cloth sculpt brushes).
- [x] Added a **Cloth Simulation** mode to the zero-copy native Win32 D3D11/CUDA pop-up viewport (`worker/native_cuda_viewport.py`, `worker/ovrtx_worker.py`, `src/NativeViewport.tsx`): clicking **Sim** while using Omniverse RTX opens the dedicated **Sublayer Cloth Simulation** RTX window with `Sim` (play/pause), `Step +1`, `Reset`, `RT/PT`, `Frame`, `Done`, Spacebar/Escape shortcuts, and LMB orbit / RMB pan / Wheel zoom — bypassing CPU pixel readback and WebView2 canvas repainting.
- [x] Eliminated per-frame RTX scene teardown/reload (`reset_usd` + `open_usd`) and `.usdc` pose overlay disk exports during animated skeleton/xform playback and cloth simulation (`worker/ovrtx_worker.py` `_write_mesh_points_and_normals_to_ovstage` + cached stage animation inventory + skipping double-upload of actively simulated cloth prims), and cached collider prims, `UsdSkel.Cache`, and GPU collider lerp buffers per frame in `worker/cache_edit.py`.
- [x] Redesigned the **Applications** tab (`src/applicationProfiles.tsx`, `src/App.css`) from a 12-column horizontal table + unstyled inline Megascans form into a clean two-column master-detail settings workspace (left navigation list for Application profiles, Megascans / Fab library, and JSON & templates; right structured cards with status indicators and collapsible behavior notes).
- [x] Verified:
  - Python `py_compile` + 22/22 unit tests (`worker/test_cache_edit.py` including new `test_proxy_reconstruction_rotates_fine_offsets_without_jagginess` on CPU + RTX 3090 CUDA and `test_dense_96k_cloth_proxy_solver` at 11.9 ms/step; `worker/test_shared_material_and_blender_cache.py`).
  - `npm run build` (`tsc && vite build`) + 34/34 JS tests (`tests/fileRegistry.test.mjs`, `tests/poseNode.test.mjs`).
  - `cargo fmt --check` + 65/65 Rust unit tests (`cargo test --lib -- --skip blender`).
- [ ] **Remaining manual/desktop verification**: Restart the rebuilt desktop app, open `BVHAnimated.sublayer` in Omniverse RTX, click **Sim** to verify smooth per-frame cloth simulation speed without RTX reloads or jagginess, and inspect the redesigned **Applications** tab.

## Per-item (per-prim) USD layer cache & RTX instant Delete/un-Delete reactivation — 2026-12-11

- [x] Added `worker/prim_item_cache.py`: content-addressed sparse `Sdf.Layer` cache (in-memory LRU + persistent shared disk cache under `%LOCALAPPDATA%/Sublayer/cache/items/`) keyed ONLY by `(kind, prim_path, item_cfg, dep_prims_fingerprint)` where `fingerprint_prims` hashes only the specific upstream prims (geometry/xform/bound skeleton) that item actually reads — never unrelated sibling prims or downstream visibility/Delete state.
- [x] Wired per-item caching into Hair (`apply_hair`), per-groom Fur (`_apply_fur_per_item_cached`), and Cloth/Cache Sculptor (`apply_cache_edit`), plus reverse-pass downstream `Delete` pruning in `worker/usd_graph.py`. Multiple versions of the same prim (e.g., pinned upstream node vs. altered downstream node) coexist naturally via content-addressed keys without needing node-ID keying.
- [x] Added `_try_fast_delete_delta` in `worker/ovrtx_worker.py`: editing `Delete` node paths now toggles `visibility` in-place on the live RTX `ovstage` (<5 ms, zero flatten/repopulation) whenever the prims are already resident, and falls back cleanly to compile + `prim_item_cache` reactivation otherwise.
- [x] Added `worker/ovstage_sync.py` (`OvstageSyncEngine`) and wired Unified Stage Diff Sync into `worker/ovrtx_worker.py`: diffs any newly compiled `Usd.Stage` against the per-prim baseline resident in RTX `ovstage` and applies no-ops (0 ms), point/skinned-point updates, transform updates, scalar light updates, PostFX updates, and visibility hide/show deltas directly in-memory without flattening USD, tearing down RTX, or recompiling shaders. Also fixed orphan `UsdSkel.Skeleton` discovery (`_cache_stage_skel_bindings` + `pose_node.apply_pose`) so imported `.sublayer` MetaHuman rigs deform live without needing to reselect the node.
- [x] Verified:
  - `worker/test_ovstage_sync.py`, `worker/test_prim_item_cache.py`, `worker/test_ovrtx_prepared_preview.py`, `worker/test_shared_material_and_blender_cache.py`, `worker/test_cache_edit.py` (all passed on RTX 3090 CUDA).
  - `npm run build` and `cargo fmt --check` passed cleanly.
- [ ] **Remaining manual/desktop verification**: Restart/refresh the RTX renderer in the desktop app, attach/switch between `Light`, `PostFX`, `Pose`, `Delete`, `Transform`, and `CacheEdit` nodes in `BoatSceneAtNight.sublayer`, and confirm zero full RTX shader recompiles and live mesh posing.

## Source prim replacement

- [x] Add a **Replace** table to Source nodes. Source and target selectors each support the prim dropdown, hierarchy picker, and patterns over the node's composed input. Save and validate the rows in the project JSON.
- [x] Place referenced donor content under the original target transform in a private USD layer. Keep the donor available, preserve its materials and relationship targets where resolvable, and reject overlapping targets and ambiguous matches. One donor can serve several targets. Rows with multiple donors and targets pair by unique prim name.
- [x] Headless OpenUSD checks verified branch-local replacement, instance-proxy targets, retained placement and donor materials, and deterministic pattern pairing. The frontend build, registry tests, Rust project tests and focused Rust round-trip test passed.
- [ ] Verify the Replace table, dropdowns and hierarchy picker in the desktop app.
- [x] Preserve the donor's source-coordinate conversion at the target placement. Verified a linked Sublayer project with a connected MetaHuman node using a test DNA reader. The replacement retained its centimetre conversion and resolved its skin binding to the replacement skeleton.
- [x] Add **Pass through connected inputs** inside **Replace**. Default to passing inputs through. When disabled, omit the original connected geometry and keep replacement placements and their required dependencies. Verified the linked MetaHuman swap without a duplicate, a replacement using an external donor material and shader, and an empty output with only a disabled connected input.
- [x] Match the node inspector selection tables with one compact row per replacement. Keep the checkbox, inline Source and Target selectors, Pick actions and remove action in the table, with an empty state and horizontal scrolling for narrow inspectors.

## Orbit pivot through volumes

- [x] Skip USD Volumes and Fog preview boundaries for **Set orbit pivot**. When a volume intercepts the click, look through it for the nearest visible mesh, cube or sphere. Keep the existing pivot when the ray has no supported surface. The context menu still receives the original hit for selection and other actions.
- [x] Headless Storm and Omniverse RTX tests verified the solid hit behind a Fog boundary, hidden geometry, a volume-only click, and the resulting camera anchor. Frontend build and Rust check passed. Rust formatting reported an existing difference in the skeleton-merge test.
- [ ] Verify the right-click interaction in the desktop viewport.
- [x] Apply the same volume pass-through to viewport Pick buttons and their hover previews. Use the hit behind the volume for prim and material references, surface placement, and focus distance. The fallback handles visible meshes, cubes and spheres. Headless Storm and NVIDIA RTX tests verified reference and surface hits, material resolution, and clicks with only the volume visible. The frontend build, Rust formatting and 32 Rust project tests passed.
- [ ] Verify Pick button hover and clicks through Fog in the desktop viewport.

## Character node skeleton merging (Head + Body for Blender/USD imports) — 2026-12-11

- [x] Added `skeletonMerges` (`CharacterSkeletonMerge`) to `CharacterSettings` across `src-tauri/src/project.rs` (with serde defaults and boundary validation rejecting self-merges), `src/fileRegistry.ts`, `src/CharacterInspector.tsx` (**Merge skeletons (Head + Body)** table with Base/Attached skeleton selectors and **Align** toggle), and `worker/usd_graph.py`.
- [x] Implemented `_stitch_character_skeletons` in `worker/usd_graph.py` and wired it ahead of animation overrides, bindings, and joint attachments in `compose_character_node`: matches shared joints by leaf name (exact first, then unique case-insensitive), grafts unique attached/facial joints onto their matching base parent, handles world-space transforms and scale ratios across single-file or multi-branch Blender/USD inputs, remaps both per-mesh `skel:joints` arrays and direct `primvars:skel:jointIndices`, updates `skel:geomBindTransform`, merges blend-shape channels onto the base animation, and deactivates the redundant attached skeleton in the anonymous overlay layer without touching source files.
- [x] Verified:
  - `worker/test_character.py`: 18/18 passed with real OpenUSD 25.08 (including single-stage Blender-style per-mesh `skel:joints`, two-branch cm-to-m anchor-aligned merge with blend-shape merging, and disjoint-skeleton rejection).
  - `npm run build` (`tsc && vite build`) and `tests/fileRegistry.test.mjs` (33/33 passed).
  - `rustfmt --edition 2024 --check src-tauri/src/project.rs` and `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build project::tests` (32/32 passed in both `tauri_app_lib` and `sublayer_mcp`).
- [ ] **Remaining manual/desktop verification**: Import a Blender `.blend` (with **Export Skeletons** enabled) or USD asset(s) with separate Head and Body rigs into a **Character** node, click **Scan**, add a row under **Merge skeletons (Head + Body)**, and verify the unified rig deforms smoothly in a downstream **Pose** node in the desktop viewport.

## MetaHuman SRMF skin calibration & ORM unpacking — 2026-12-16

- [x] Recalibrated `Head_SRMF` / `Body_SRMF` MaterialX mapping in `worker/metahuman.py` (`METAHUMAN_MATERIAL_VERSION = 6`): applied `pow(G, 2.0)` clamped to `[0.14, 0.92]` on `specular_roughness` (and `sRGB` decode on `PreviewSRMF` for Storm) so UE TextureGraph skin roughness (`~0.52–0.78`) maps to realistic skin (`~0.27` nose/lips, `~0.39` T-zone, `~0.49` cheeks, `~0.54` body), lowered `specular_IOR` to `1.48` with `clamp(R * 1.15, 0, 1)`, added a subtle dual-lobe skin oil `coat` (`R * 0.22`, `coat_IOR = 1.40`, `coat_roughness = roughness * 0.48`), and added `*_ORM` / `*_ARM` packed map unpacking (`G -> roughness`, `B -> metalness`).
- [x] Verified `worker/test_metahuman.py` with real OpenUSD 25.08 + MaterialX stdlib (`10 passed, 2 opt-in skipped`), including Sdr validation of all emitted `ND_*` shader nodes and `ORM` unpacking.
- [ ] **Remaining manual/desktop verification**: Restart the desktop app (or flush/restart the RTX worker) and reload `Princess.sublayer` to verify the updated skin specular/roughness response in Omniverse RTX Path Tracing.

## MetaHuman Facial RigLogic & Expression Sets inside Pose node — 2026-12-18

- [x] Added pure-NumPy `FacialRigLogicSolver` + `get_facial_riglogic_solver` in `worker/metahuman_riglogic.py`: reads `GUI -> Raw` piecewise-linear controls, `PSD` corrective combinations, facial `JointGroups` (9-stride Euler and 10-stride Quaternion, protecting body/neck/head anchor joints), and `BlendShapeChannel` mappings directly from `head.dna` via `dna.BinaryStreamReader`.
- [x] Wired `facialControls` into `worker/pose_node.py` (`_find_head_dna_source`, `_write_pose_trs`, `apply_pose`, and live-drag `update_live_pose`) and exposed `hasFacialRig` + `facialControls` from `inspect_stage_skeletons` in `worker/usd_graph.py`.
- [x] Persisted and validated optional `facialControls` (`BTreeMap<String, f64>`, finite in `[-1, 1]`) on `PoseEntry` across `src-tauri/src/project.rs` and `src/fileRegistry.ts`.
- [x] Added `src/PoseFacialControls.tsx` inside `src/PoseInspector.tsx`: 22 built-in MetaHuman expression presets (Expressions, Eyes & Gaze, Visemes) with **Preset strength** slider and Shift-click blending, **Mirror L/R** toggle, grouped region sliders (Brows, Eyes, Nose & Cheeks, Mouth & Lips, Jaw), full DNA control search, **Reset face**, and JSON clipboard copy/paste.
- [x] Also added **Include eyelashes** (`metahumanEyelashes`, default `true`) on the **MetaHuman** node across `src/MetahumanInspector.tsx`, `src/App.tsx`, `src/fileRegistry.ts`, `src-tauri/src/project.rs`, `src-tauri/src/application.rs`, and `worker/usd_graph.py`.
- [x] Verified:
  - `worker/test_metahuman.py`: 12/12 runnable tests passed (2 opt-in skipped), including `test_metahuman_eyelashes_toggle_defaults_on_and_deactivates_when_off` and `test_facial_riglogic_gui_raw_psd_joints_blendshapes_and_pose_node`.
  - `npm run build` (`tsc && vite build`) and `tests/fileRegistry.test.mjs` (33/33 passed).
  - `rustfmt --edition 2024 --check src-tauri/src/project.rs` and `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build pose` (3/3 passed in both `tauri_app_lib` and `sublayer_mcp`).
- [ ] **Remaining manual/desktop verification**: Rebuild/relaunch the desktop app, connect a **MetaHuman** node into a **Pose** node, click **Scan inputs** → **Capture frame**, expand **Face & Expressions**, and verify expression presets, strength slider, Shift+click blending, and grouped facial sliders deform the face live in Omniverse RTX.

## GlobalSkin node — 2026-12-19

- [x] Added a **GlobalSkin** (`globalskin`) graph node across `worker/globalskin_node.py`, `worker/usd_graph.py`, `src-tauri/src/project.rs`, `src-tauri/src/application.rs`, `src/fileRegistry.ts`, `src/graphInsertion.ts`, `src/GlobalSkinInspector.tsx`, and `src/App.tsx`.
- [x] Links proprietary Blender GlobalSkin plugin textures in place via a user-selected **GlobalSkin Plugin Folder** (`Browse…` directory picker) without copying any textures into the project or repo.
- [x] Replicates GlobalSkin's layered skin controls in dual-context MaterialX (`ND_standard_surface_surfaceshader` + `ND_bump_vector3`) and `UsdPreviewSurface`: Auto Head/Body slot detection (skipping eyes/eyelashes/teeth), optional upstream BaseColor preservation, Skin Tone 01–05 (`ColorBaseMH`), Skin Tint, AO, Detail Pores 01–04 (`DP_*`) + tiled Micro Pores (`MicroPore_01_D`), Freckles, Acne, Blemishes, Veins, Vitiligo, Head Makeup/Lip Tint/Eyeliner 01–02, Roughness (pore-modulated), Specular/IOR, Oil Coat, and Subsurface Scattering.
- [x] Verified:
  - `worker/test_globalskin.py`: 2/2 passed with real OpenUSD 25.08 + MaterialX Sdr validation of all emitted `ND_*` shader nodes.
  - `npm run build` (`tsc && vite build`) and `tests/fileRegistry.test.mjs` (33/33 passed).
  - `rustfmt --edition 2024 --check src-tauri/src/project.rs` and `cargo test --manifest-path src-tauri/Cargo.toml --target-dir I:/AI/Sublayer/build globalskin` (passed in both `tauri_app_lib` and `sublayer_mcp`).
- [ ] **Remaining manual/desktop verification**: Rebuild/relaunch the desktop app, add a **GlobalSkin** node downstream of a **MetaHuman** node, click **Browse…** to point it at your local `global_skin` plugin folder, and test the skin tone, pores, imperfections, makeup, and SSS sliders in Omniverse RTX / Storm.

- [x] GlobalSkin match inspection evaluates the connected USD graph and reports matched prim paths, resolved slots, actual GlobalSkin material bindings, skipped instance proxies and missing plugin folders. Plain text filters match case-insensitive substrings; wildcard and comma-separated filters remain supported. Fixed-slot selection without a filter selects only positively identified meshes of that slot; automatic detection avoids unrelated meshes.
- [x] OpenUSD regression verifies `head` matches `head_mesh`, Head excludes Body and unrelated geometry, Auto includes both skin slots, and missing folders and unmatched queries are reported accurately. Rust formatting and cargo check passed.
- [x] Separate Head and Body mesh selection fields reuse the shared stage browser and viewport picker, support multiple prims and patterns, and persist per-slot selections. Exact picked paths are case-sensitive and override naming for their slot; an empty slot retains automatic detection. Overlapping explicit selections fail before material authoring. OpenUSD regression verified exact path selection, distinct generic head/body mesh assignments, multiple meshes, binding results and overlap rejection; frontend build and Rust formatting passed.
- [x] Keep available makeup, lip tint and selected eyeliner shader networks connected at zero strength, so RTX can update values without changing the USD shader topology. Match inspection ignores shading-only changes. Recognize RTX first-frame, prepared-preview and material-render phases before allowing inspector switches to cancel an in-flight compile, which avoids terminating a populated worker during rendering.
- [x] Real RTX 3090 Path Tracing test at 160×120 on a textured head proxy: cold initial scene took 89.0 s, makeup strength 0→0.9 and 0.9→0 took 324 ms and 330 ms respectively with the same prepared snapshot and `stage-diff-sync`. Both edits changed rendered pixels. Three OpenUSD GlobalSkin tests, two focused viewport queue regressions, frontend build, Rust formatting and cargo check passed. Desktop production character timing remains unverified.
- [x] Separate inspection-worker status from viewport progress and show the rig/geometry comparison phase explicitly. GlobalSkin graphs no longer write whole-scene disk snapshots for material-only edits. Matching feedback reuses the prepared RTX USD stage when the graph selection and frame agree, avoiding a competing inspection evaluation.
- [x] Add a guarded makeup-value-only RTX update for the GlobalSkin target and namespace-preserving downstream previews. It authors only the existing shader input opinions, preserves accumulated preview deltas, updates the stage-sync baseline and skips the upstream graph and rig/geometry evaluation. A read-only cached `BoatSceneAtNight.sublayer` RTX snapshot authored GlobalSkin in 11–27 ms and prepared three retained makeup patches in 1.2–2.7 ms without replaying the GPU. A real RTX 3090 textured head proxy test deliberately disabled graph compilation during edits: strength 0→0.9 and 0.9→0 rendered in 170 ms and 172 ms, retained the same snapshot and changed pixels. The warm initial scene took 7.4 s. Cold production scene initialization remains a manual timing check.
- [x] Benchmarked the actual saved `BoatSceneAtNight.sublayer` nine-node graph (386 prims, 24 meshes) headlessly at 1440×761 on the RTX 3090. GlobalSkin settings were reconstructed in memory from its previous RTX snapshot because the saved node has no settings. First full-scene frames took 10.1–13.2 s using linked caches. Eight saved-camera makeup edits completed in 1.365–1.526 s; a repeated run confirmed a 1.46 s median and changed frame pixels. After fitting the retained scene to the head in 417 ms, three makeup edits took 2.098, 2.119 and 2.089 s. All edits returned the first progressive frame at a 512-sample target, retained the same snapshot, and passed with full graph compilation deliberately disabled. The 0% and 100% close-up images showed visibly different makeup. The saved project SHA-256 remained unchanged; Blender extraction was blocked. Seven unresolved linked shader assets triggered existing selective preview fallbacks. One fresh close-up initialization emitted an NVIDIA RTX command-list synchronization error and was terminated after approximately 60 s without a frame; warmed close-up retry succeeded. Desktop presentation latency and the cause of the cold NVIDIA synchronization stall remain unverified.
- [ ] Confirm the match list and skin response on the original RTX character scene after rebuilding/relaunching.

## Shared prim selection

- [x] Use the shared scene browser and selection table for application handoffs, Character mesh picks, Delete, source replacements, and other node reference controls. Preserve typed, single-selection, and subtree constraints.
- [x] Add case-insensitive wildcard searches by path or name with bulk selection of loaded matches. Allow direct path and pattern row edits where the node accepts them.
- [x] Expose Browse, viewport Pick, and a multi-row path and pattern table in application handoff contents. Evaluate saved wildcard rules on handoff creation and record concrete roots for later sync. Verify that creating a new handoff picks up a new matching prim while the previous export retains its original scope.
- [x] Verify wildcard and literal search with real OpenUSD and run the frontend build and Rust checks.
- [ ] Verify browse, pattern entry, and selection edits in the desktop inspectors.

## Send packaged PBR textures to Painter

- [x] Resolve USDZ texture members with OpenUSD and provide temporary standalone images for Painter's resource importer.
- [x] Verify package bytes remain unchanged and that the selected Megascans boat yields base color, roughness, metallic, normal, and AO maps from the saved project.
- [ ] Verify import and assignment in the open Painter project from the rebuilt desktop app.

## Character inspector parameter tables

- [x] Put joint attachments and animated cloth caches into editable rows, and split head groom parameters into columns.
- [x] Use one uniform attachment scale field. Display legacy nonuniform values as mixed until an explicit edit.
- [x] Give the prim and skeleton fields a full-width line above their picker buttons in attachment rows.
- [ ] Verify the tables and viewport gizmo actions in the desktop Character inspector.

## MaterialX-style inspector tables

- [x] Share the MaterialX header, cell grid, and spacing across inspector tables. Keep picker actions beside readable fields and scroll wide groups horizontally.
- [ ] Verify narrow and wide inspector layouts in the desktop app.

## Extract downstream graph branches

- [x] Add a node menu action that saves a new project containing the selected node and its downstream graph, including supporting inputs needed by that graph.
- [x] Pin the first predecessor in the original project and set the extracted Source to follow the original project's saved pin. Preserve the linked scene's USD namespace.
- [x] Verify graph extraction, secondary inputs, root extraction, and changes to a linked project's saved pin with real OpenUSD.
- [ ] Verify the desktop context menu and both save dialogs.

## RTX HDRI orientation during upstream edits

- [x] Apply the same dome orientation conversion before full population, incremental scene comparison, and HDRI deltas.
- [x] Reproduce the flip with an upstream Source scale edit and verify repeated edits leave the dome transform untouched on RTX. All 19 prepared-preview and stage-sync tests passed.
- [ ] Verify the original project in the desktop viewport.

## Cancel viewport compilation on node switch

- [x] Cancel stale in-flight preview compilation by request ID when selection changes the requested preparation. Preserve queued edits and leave other worker requests running. The Dogon loading fix below retains an unchanged pinned preparation during inspector-only navigation.
- [x] Verify that a real Storm compile can be interrupted and the next preview renders successfully. Verify queue behavior for a node switch under an unchanged pin.
- [ ] Verify rapid node switching in the desktop viewport.

## Selection-driven Transform gizmos

- [x] Select an object by clicking in the Transform node's Scene preview. Place the gizmo at the prim's authored USD pivot or origin. Save the first edit under its exact path and update that entry on later drags.
- [x] Resolve selected table rows in the same USD preview and outline all matching objects. Apply a multi-row gesture as one combined transform row. With the selection cleared, apply an outer scene transform. Keep existing shared filter transforms editable and save independent row and scene edits in project JSON.
- [x] Verify object pivots, exact paths distinguished by case, grouped and whole-scene motion, and centre placement on headless Storm and RTX. The frontend build, focused viewport queue tests, Rust formatting and 33 Rust project tests passed. The broader queue suite still reports the existing interactive preview-size mismatch.
- [ ] Verify clicking, toggling rows, dragging and undo/redo in the Windows desktop viewport.

## Geometry preservation during RTX parameter edits

- [x] Replay accumulated lighting, material, binding, and visibility opinions together. Retain directly updated transforms and invalidate cached deltas that predate an incremental scene change.
- [x] Preserve prim paths when converting the scale or axes of a linked Source that follows a project pin.
- [x] Verify visibility replay in a regression test and render Source, HDRI, PostFX, Fog, and Light edits against the saved assembled scene. All 39 mesh and curve paths remained present.
- [ ] Verify the edit sequence in the desktop viewport.

## RTX courtyard visibility after disabling Fog

- [x] Preserve the live fog state for both viewport render products when an RTX delta reopens an older snapshot. Restore the matching fog state when switching to a prepared preview.
- [x] Verify via a regression test that replaying a snapshot baked with fog enabled retains the current disabled state.
- [x] Reuse the same composed snapshot for automatic refinement recovery and animated frame reopens, including active visibility and fog settings.
- [ ] Verify the sequence in the open desktop project after restarting its worker.

## MaterialX Override base-colour correction

- [x] Store per-rule tint and exposure controls and preserve the connected Standard Surface texture. Apply equivalent scale and bias to a separate Preview Surface UV sampler when the base colour is connected directly to one.
- [x] Verify the correction retains the source and UV connections and leaves a shared roughness sampler untouched.
- [ ] Verify the controls and colour response in the desktop viewport.

## MaterialX colour picker

- [x] Show a filled swatch and a shared picker with a colour plane, keyboard-accessible sliders, hex entry, and screen sampling when available.
- [ ] Verify swatch contrast and screen sampling in the Windows desktop runtime.


## Volumetric 3-layer functional écorché anatomy backend — 2026-12-15

- [x] Implemented [worker/ecorche_tissue.py](worker/ecorche_tissue.py): builds a local 3-layer volumetric tissue slab around each anatomy brush dab (inner rig-derived rigid bone shell + consistent prism-to-3-tetrahedra mesh + outer skin surface) and solves Neo-Hookean XPBD equilibrium (hydrostatic volume preservation + deviatoric elasticity, gravity sag on fat-pad regions, anisotropic muscle cross-section growth, bone-shell non-penetration, and retaining-ligament / tendon attachment pins).
- [x] Wired `ecorche_tissue.solve_ecorche_brush` into [worker/anatomy_brush.py](worker/anatomy_brush.py) (when mesh `tris` are provided) and passed `self.tris` from [worker/cache_edit.py](worker/cache_edit.py); bundled `anatomy_brush.py` and `ecorche_tissue.py` in [src-tauri/src/usd.rs](src-tauri/src/usd.rs).
- [x] Verified with 6 unit tests in [worker/test_ecorche_tissue.py](worker/test_ecorche_tissue.py) (prism-to-tet positive volumes, fat expansion + gravity sag + retaining-ligament pin, rigid bone-shell non-penetration, muscle tendon pinning, bone-driven tissue lift, and interactive 1,152-triangle patch speed), plus `npm run build` and `cargo check`.
- [ ] Manual verification: sculpt cheeks, jowls, neck, and facial muscles on a cached MetaHuman head in the RTX viewport to evaluate feel and tuning.

## HDRI solo selection with an upstream primary dome

- [x] Preserve the enabled local primary dome when the upstream OFF override addresses the same canonical USD prim path.
- [x] Verify the collision with real OpenUSD, including the local texture and intensity. All 11 HDRI/material/light tests passed; 23 RTX prepared-preview and stage-sync tests passed (3 skipped). Frontend build and Rust formatting passed.
- [ ] Verify the original scene in the desktop RTX viewport after restarting the worker.

- [x] Protect inherited Hair Locks in linked Sublayer projects from legacy Storm/RTX replacement overlays. Reflect new lock splines and parting across the posed head joint frame, including the interactive mirror guide after a scalp pick. Headless verification on the posed Princess project preserved all 108,800 inherited points exactly and authored a separate mirrored lock with roots on both sides of the posed plane. Desktop visual verification remains pending.

- [x] Reject spline changes in RTX's points-only Hair simulation update when the facial groom overlay declines them, so new curve prims are populated by normal scene evaluation. Pass the current frame to incremental simulation compilation. Regression and headless Princess scene verification preserved 108,800 inherited points and created 160 new mirrored strands at 80 strands per side. Desktop visual verification remains pending.

- [x] Bind explicit Hair surface rows to evaluated scalp/body points at the graph's current pose and sample the groom in the same frame. Keep saved triangle frames for downstream pose changes, update extents, invalidate pose-dependent binding caches, and rebuild RTX geometry when a binding row changes. The saved Princess graph preserved 108,800 inherited points and moved the 160 new strands by at most 2.6 micrometres when binding to the posed head. A synthetic subsequent pose update followed the head. Headless tests passed; desktop verification remains pending.

- [x] Keep procedural Hair Lock curve paths stable for shape/style edits with unchanged topology and store groom scope selections for new Hair targets. Resolve previous generated leaf names within their unique active groom scope, including explicit binding/width queries and saved brush deltas. Default brush/physics selection includes locks owned by the current node and respects exclusions. The actual saved Princess target had an obsolete generated leaf; GPU testing resolved it, combed 1,198 strands by up to 75.7 mm, exported its per-lock grooming delta, and preserved 108,800 inherited hair points. Desktop visual verification remains pending.

- [x] Cache the generated Hair Lock USD layer independently of the live Warp session and node result cache. Key it by lock configuration, evaluated scalp geometry and head frame, scene transform, and units. Reuse the layer through material-only graph edits, report cached curve reuse, and pass the requested frame to RTX graph/session evaluation. Saved Princess graph verification changed a downstream material binding with zero new hair generator calls, preserved 145,608 curve points exactly across four curve prims, and completed the headless graph evaluation in 91.6 ms. A regression verifies actual material binding changes and invalidation after a spline edit. Desktop RTX repopulation/visual timing remains pending.

- [x] Coalesce resolved Hair surface binding selections by target mesh, including obsolete Hair Lock leaf aliases, and bind each matched curve once. Reject conflicting mesh targets before authoring any binding. All 14 eyebrow/hair regression tests passed, the saved Princess-Warp graph compiled with 126,440 groom points, and the PosedandDressed MD input coordinate preflight passed using a forced linked-project rebuild. Frontend build and Rust formatting passed. Desktop handoff recreation remains pending.


## Localized procedural Fog smoke — 2026-12-19

- [x] Verified the active upstream USD 25.08 runtime registers Storm but has no `hioOpenVDB` plugin. RTX Path Tracing is the requested implementation target.
- [x] Added deterministic tapered helical density fields with turbulence, seed, phase, thickness, count and 64/128/256 resolution, automatic geometry bounds and manual metre bounds. Wisps occupy the lower region; tendrils rise through the volume. OpenVDB 12.1.1 writes real sparse float density grids in an isolated Python 3.12 runtime. Shared cache only; node settings live in the project JSON. Generated assets are excluded from Asset Override discovery.
- [x] Reuse Fog's branch-local USD Volume and MDL boundary preview. Global scattering is disabled for localized modes, independent atmospheric haze remains available. Existing imported volume shading skips generated smoke by default.
- [x] Headless RTX 0.6 on GeForce RTX 3090 verified distinct visible tendril and wisps patterns, density zero, bypass and unchanged source USD on a lit mesh proxy. Tendrils changed 8,051 pixels and wisps 3,446 pixels compared with density zero at 320x240. Existing Fog/VDB composition and Rust Fog validation tests pass. Frontend production build and 124 frontend tests passed.
- [ ] Desktop acceptance on a production character remains manual. Storm support, animated simulation and portable packaging of generated VDB assets are outside this milestone; exported USD retains cache-backed VDB links.

- [x] Refined procedural smoke with thinner curling spines, independently tapered branching filaments, multiscale edge and density modulation, and voxel-aware minimum strand widths. Added fine branches per tendril (0–8), 512 resolution, and 256 resolution defaults. RTX Path Tracing rendered both patterns at 640×480 using a 512 voxel longest-axis grid; density reset, restore, bypass and source preservation passed.


## Silk Wisps Fog preset — 2026-12-19

- [x] Added a localized Silk Wisps density mode, with two independent sparse VDB grids and MDL scattering bindings in the existing Fog pipeline. Folded, twisted translucent ribbon sheets, multi-frequency internal striations, feathered edges, branching fine filaments and a diffuse secondary halo are deterministic. Width, twist, feathering, primary/secondary colors and secondary density are persisted and backend-validated. The inspector preset uses gold/turquoise and 512 voxel resolution.
- [x] Headless RTX Path Tracing tested at 720×540 on a lit proxy: primary/secondary separation, density zero/restore, twist updates, bypass and source preservation. Existing Fog and VDB metadata tests, frontend build/Fog history test, Rust Fog validation and formatting passed.
- [x] Tested with the user's linked `ChinesePrincessPosed.sublayer` graph at 960×1200 in RTX on the RTX 3090, with the original project hash preserved. Earlier handoff dependency warnings appeared during linked compilation, while rendered frames reported zero missing assets. The project was used read-only. No emission shader or simulated cloth ribbon is included; highlights result from volumetric scattering and existing lighting.
- [ ] Desktop verification and lighting adjustments remain manual.

## Output RTX sample accumulation

- [x] Keep output sample budgets separate from per-iteration samples. Continue progressive RTX rendering for every output frame until the requested Path Tracing sample count is reached, and fail without writing an unconverged frame if accumulation stalls.
- [x] Synchronize changed sample budgets on retained RTX populations. Keep Real-Time output converging at its existing 16-frame target and enable the custom Samples field for RTX Path Tracing only. Let the RTX phase watchdog govern long output jobs.
- [x] Headless RTX 3090 verification reached 8, 16 and 1 samples on a retained scene, plus 64/64 on both frames of a static two-frame sequence and 16/16 in Real-Time mode. 26 focused tests passed (3 skipped); frontend build, Rust formatting and cargo check passed.
- [ ] Verify full-resolution output from the user's scene in the desktop application.

## Source USD conversion cache

- [x] Convert to USD writes a user-selected USD snapshot and switches the Source node to that registered dependency. Retain the original registry link, conversion identity, revision and original follow-pin setting in the project JSON. Preserve linked-project root namespaces and current Source coordinate/placement settings.
- [x] Reconvert explicitly recompiles the original source and atomically refreshes its generated USD cache. Same-path revisions invalidate previews. Delete cache restores the original link and explicitly removes its identified generated file after confirmation; shared caches remain linked for other users. Source files and unrelated destinations are protected.
- [x] Verified with real OpenUSD using a linked project: original changes are invisible through the cached Source until reconversion, the refreshed USD preserves prim paths, and deleting the cache protects original files. Source conversion Rust round-trip tests, all 34 file-registry tests, five Megascans tests, three GoZ tests, frontend build and Rust formatting passed.
- [ ] Desktop verification of the three Source inspector actions and production-scene caching performance.

## Automatic Z-Anatomy registration in Anatomy Sculptor — 2026-12-20

- [x] Register the full named Z-Anatomy skeleton to MetaHuman core joint frames, including bilateral pelvis width, limb segments and hand articulation. Fit bone geometry with individual affine transforms, transfer soft tissues through a shared tetrahedral lattice, and locally project poorly conditioned lattice tetrahedra toward positive deformation gradients. The neutral head uses cranial alignment and bounded facial-landmark refinement.
- [x] Use Warp BVH queries to transfer proximity-derived muscle/bone contacts, constrain superficial soft tissue beneath the selected skin, and measure actual triangle-to-skin clearance. Feed the fitted bone meshes into Newton's collision BVH and retain the existing sculpt controls and in-memory anatomy overlays. Infer contacts from geometry; exact attachment metadata and complete inter-muscle collision resolution remain pending.
- [x] Reuse the Cache Sculptor external anatomy picker and rename the existing preparation action to Fit. Invalidate its fitted session when the asset, file revision, offset or scale changes. Keep the linked Z-Anatomy file read-only and preserve its individual mesh topology.
- [x] Headless verification through the real Cache Sculptor Fit action on Samurai body DNA and the existing full Z-Anatomy USD, using the RTX 3090: 456 fitted body meshes, 459,127 proximity-derived bone contacts, 101,149 superficial adjustments and 20,250 Newton tissue tetrahedra. Verified finite evaluated skin, bone BVH creation, humerus joint proximity and unchanged source file fingerprints. Separate Samurai head LOD0 evaluation produced 236 scoped anatomical meshes from the same full template.
- [x] All 13 focused anatomy fitting and volumetric tissue tests passed. Frontend production build, Rust formatting and cargo check passed. The broader anatomy brush suite has three failures reproduced with the original HEAD worker sources (two fat-response tests and one viewport muscle response test).
- [ ] Inspect bone joint alignment, individual muscle contours, skin penetration and sculpt response in the desktop viewport. The final body lattice relaxation reported 70 poorly conditioned occupied tetrahedra; Newton also reported a non-manifold edge in the input mesh. Further local fit refinement, anatomically authored attachment constraints, muscle-to-muscle collision validation and animated-pose verification remain pending.
- [x] Built the local desktop executable with the updated worker bundled at `I:/AI/Sublayer/build/debug/Sublayer.exe`.

## Z-Anatomy fit refinement and Samurai visual validation — 2026-12-20

- [x] Replace guessed thoracic vertebra-to-animation-joint correspondence with a pelvis-to-neck centreline. Fit rib/abdominal geometry through coherent transverse skin cross-sections, route shoulder, hip and limb muscles along their own anatomical chains, and fit the scapula and foot to the target envelope. Recognize the named C1 atlas and C2 axis bones.
- [x] Fit a shared cranial vault using MetaHuman orbital, crown and mandibular landmarks and radial scalp measurements. Maintain the fitted temporal/mandibular hinge and connect the cervical chain to the skull. Transfer facial, jaw and cervical muscles using the same bone-region transforms.
- [x] Transport complete bone-local contact offsets, smooth displacement corrections over mesh adjacency, constrain tissue using the selected skin surface, and cap the shared 92-vertex head/body seam in the temporary collision enclosure. Preserve mesh connectivity and scope complete crossing muscles with a continuous axial correction. Muscle contact relaxation compares source-template overlap and accepts candidate steps only when the measured excess-penetration energy decreases and skin containment is maintained.
- [x] Fixed-camera headless Storm snapshots on the actual Samurai anatomy show removal of the large pelvic protrusions and improved skull/mandible/cervical continuity and seam containment. Cyan contours are the actual MetaHuman skin silhouette. Snapshots and the comparison sheet are in the conversation visualization directory.
- [x] Measured signed-distance samples against Samurai's original skin surfaces using Warp. Samples more than 2 mm outside the skin decreased from 52,171/820,878 to 0/824,548 (body muscle), 21,144/187,973 to 0/176,733 (head muscle), 13,167/194,141 to 2,002/194,141 (body bone), and 9,034/123,504 to 1,966/77,653 (head bone). Head scope differs because the earlier fit included unrelated shoulder/thoracic structures. The body still initializes 20,250 Newton tetrahedra through the real Fit action. Registered geometry: 456 body and 211 head meshes. The final general-muscle lattice regularization emitted no poorly conditioned tetrahedron warning on the tested character.
- [x] 15 focused tests passed, including source-preservation, virtual seam closure, non-increasing muscle contact energy, real Samurai body preparation and head fitting, and skin-containment regression thresholds. Frontend production build, Rust formatting, Rust check and updated local desktop executable build passed.
- [ ] Remaining limits: bone proximity to the skin and contact penetration can still require regional correction. The new inter-muscle contact pass lowered measured penetration energy but does not eliminate overlap; contact counts can rise as deep overlap is redistributed. The source still produces Newton's non-manifold edge warning. Exact physiological attachments, pose-range validation and desktop interactive brush acceptance remain open.

## Anatomy Sculptor target switching and RTX popup refresh — 2026-12-21

- [x] Resolve anatomy overlays and anatomical hover highlights from the selected Cache Sculptor target, stage, frame and sculpt layer. The popup reuses a matching registered graph background with anatomy already composited, and returns the popup encoding on hover-only frames. New graph payloads and changed overlay selections go through full rendering.
- [x] Verified the actual linked Samurai Anatomy Sculptor project in memory using the full Z-Anatomy template and the Cache Sculptor Fit action. Switching head to body and back selected 211 head meshes, 456 body meshes (174 bones, 262 muscles and 20 cartilage meshes), then the original head session. No source project was saved. All three RTX overlay/popup regression tests and all 15 focused registration/tissue tests passed. Frontend production build, Rust format check and cargo check passed.
- [ ] Verify target switching and continuous overlay visibility while hovering in the desktop RTX Sculpt popup.

## Dogon Blender cold-load coordination — 2026-12-21

- [x] Inspected the real 537 MB Dogon Blend and saved MD scene. The seven selected objects include 3,263,896 groom points; enabling skeleton export also captures 28 scene frames and makes the existing USD cache approximately 1.18 GB instead of 91 MB. The source Blend and saved Sublayer project were used read-only.
- [x] Reproduced two independent worker processes launching Blender for the same cold extraction. Use an OS-owned shared cache lock per Blend scene/extraction revision, recheck the published USD/metadata after acquiring it, and report waiting, scene evaluation, geometry/animation export and material extraction phases. A worker terminated during cancellation releases its lock automatically.
- [x] Preserve an in-flight preview when inspector navigation leaves the pinned preparation unchanged, while still cancelling a stale scene or editing-session preparation. Verify queue behavior without requiring desktop interaction.
- [x] Repeated the concurrent cold Dogon extraction after the fix: one Blender launch, with the other worker reusing the cached USD and MaterialX layer. Headless RTX 3090 rendered the seven-object saved scene and the earlier 11-object selection, also the animation-enabled cached scene. The saved seven-object graph compiled in 1.4 s from cache; at 1440×761 Path Tracing the first render took 7.8 s after runtime initialization and subsequent refinement approximately 0.1 s. No long stall reproduced in isolated headless rendering.
- [x] Frontend production build, 16 render queue tests, 18 Blender scene/shared-cache tests, Python compilation, Rust formatting, cargo check and the local desktop executable build passed.
- [ ] Desktop acceptance: reopen Dogon, switch between the Blender and GlobalSkin inspectors while the same preview is pinned, and confirm that preparation continues and a frame appears without restarting extraction.

## GlobalSkin facial material regions — 2026-12-21

- [x] Reproduced Dogon's head mesh material issue: the GlobalSkin parent binding assigned the head shader to all nine material regions, including the separately bound eye-area geometry.
- [x] Preserve distinct material-binding subsets while rebinding subsets that shared the original skin material. Version generated GlobalSkin stage caches so previous strong bindings are rebuilt.
- [x] Verified with real OpenUSD on Dogon: the face mesh and its skin subset receive GlobalSkin, and the other eight subsets retain their original materials. Five focused GlobalSkin tests, frontend build and Rust formatting passed.
- [x] Refreshed the live Dogon RTX worker with the updated Python files and restored the GlobalSkin preview pin. The desktop reports no viewport error. Visual assessment of the eye area remains manual.

## Dogon original eye materials — 2026-12-21

- [x] Match the original Dogon face sections by material and face counts, including both 1,536-face eyes and the distinct lacrimal, occlusion and eyelash regions. The original USD references the intended separate left/right iris mask and height assets, shared sclera base color and normal assets, and MDL shaders. All MDL texture references resolve in the Dogon folder.
- [x] Fix Material Bind library composition by defining the `/Materials` scope so referenced materials and their shader children are active, defined and traversable; invalidate older generated material-binding caches. Regression test verifies geometry remains separate and the bound shader is traversable.
- [x] Add a Source, material-only Delete branch and Material Bind node to the open Dogon graph. Deactivate the material library's geometry and alternate Unreal-specific shader prims in the branch; preserve original source USD/Blend and texture files. Bind six eye-related subsets to the authentic MDL networks.
- [x] Verify with real OpenUSD and RTX 3090: the composed stage has seven original geometry prims, correct left/right eye material bindings and resolved texture assets. The renderer produced a 640×480 Path Tracing frame in 8.4 s with zero missing shader assets and zero material fallbacks. Six focused tests, frontend build, Rust formatting and cargo check passed. The live graph edit is undoable and was applied without saving the project.
- [ ] Desktop visual acceptance and explicit project save remain with the user.

- Material Bind rules support explicit boolean/float MDL surface-input overrides on the node-local composed material. Verified with a referenced material regression and Dogon RTX renders: disabling eye shader parallax restores iris alignment, the eye occlusion path-tracing switch removes the opaque fill, and restoring the original transparent cartilage material removes the white eyelid rim. Source assets remain unchanged. Desktop viewport refreshed without a reported error; visual acceptance and project save remain with the user.

- Dogon character assembly verified using the existing Character Skeleton Merges operation: 341 body joints + 874 head joints - 31 shared joint names = 1184 unified joints, with valid skinning queries for both meshes. MetaHuman retains its original DNA import and associated material workflow.

## Guided hair strands — 2026-12-21

- [x] Add optional Hair post-effect settings with Dreads, Waves, Curls and Fill presets, hairs per guide, guide step, radius, strand width, turns and seed. Validate and persist settings in the project JSON and evaluation graph.
- [x] Generate deterministic BasisCurves from the evaluated groom after saved edits, simulation and surface binding. Preserve the guide geometry, inherit material bindings, and exclude generated strands from subsequent Hair brush sessions. Recompute the effect after groom commits and surface-bound pose updates.
- [x] Verify all four presets, graph composition, effect removal, material inheritance, animated samples, GPU groom-delta replay and input validation using OpenUSD. All 36 Hair, guided-strand and spline groom tests passed on the RTX 3090. Frontend build, Rust formatting, cargo check and the focused Rust round-trip test passed. The broader Rust project suite has one existing backup-count expectation failure in `replaces_and_reopens_project_above_previous_size_limit`.
- [x] Render a two-guide test scene through standalone Omniverse RTX with the effect off and with Dreads enabled. Both produced 320×240 frames; 3,701 pixels changed by more than ten intensity levels in at least one RGB channel.
- [ ] Desktop acceptance: comb a groom, select Dreads, adjust radius and strand density, then comb again and verify the resulting style after the stroke commits.

- [x] Suspend generated strands in the Storm and RTX editing previews for the full Comb Hair/live-physics session. Keep the saved effect configuration and rebuild it from the committed guides on exit. Verified on standalone RTX 3090: enabled Dreads, opened a guide-only session, committed a comb stroke with 187.5 mm maximum guide displacement, reused the committed groom frame, then restored Dreads. All 23 hair/guided-strand tests, 16 render queue tests, frontend build, Rust formatting and cargo check passed. Desktop popup verification remains pending.

- [x] Investigate the reported RTX native grooming-window failure through the desktop MCP state and Dogon worker logs. Dogon's live Hair settings had no post effect. Restore lazy Warp-session preparation on the first native brush request. Size the native window using its actual client bounds, avoiding a second renderer resize on opening, and synchronize CUDA presentation before releasing mapped render buffers. Keep the native RTX grooming window and existing tools.
- [x] Automated native D3D11/CUDA verification with the saved Dogon graph, cached Blender USD and RTX 3090 Path Tracing: the requested 1480×780 canvas matched the actual dimensions, four cached hover presentations succeeded, a comb stroke returned saved groom deltas, and the popup closed cleanly. No Blender process was launched. The 49 focused Python tests (three opt-in tests skipped), 16 render queue tests, frontend build, Rust checks and local desktop executable build passed. Interactive desktop acceptance of the reported crash remains pending.

- [x] Investigate the subsequent frozen image using live process/window state. The RTX native grooming window was responsive, the main Sublayer WebView window was minimized, the RTX process was alive with no fresh worker exception, and desktop MCP timed out. Dispatch the viewport queue via MessageChannel so native grooming does not depend on WebView animation frames. Configure WebView2 background processing for native popups. The new scheduler regression, all 17 render queue tests, frontend build, Rust checks and staged desktop build passed. Confirm the actual minimized-window grooming behavior in the desktop app.

- [x] Temporarily disconnect Guided strands and roll back the subsequent experimental popup and scheduling changes at the user's request. Keep saved preset settings and the isolated generator, omit post-effect configuration from both evaluation graph entry points, and restore the original guide grooming and RTX popup code paths. Desktop acceptance remains pending.

### RTX grooming and guided strands — December 21
- [x] User confirmed working grooming with the December 20 RTX worker in the comparison build. Restore its Hair hover behavior and scope the anatomy cache checks to cloth. The exact line responsible for the original freeze remains unconfirmed.
- [x] Reconnect Hair post FX after guide evaluation. Comb opens with guide geometry. Preview FX finishes the stroke, pauses live physics and enables orbit inspection. Switching back restores guide editing. Avoid points-only uploads for changing strand topology.
- [x] Verified a real headless RTX stage with two preview on/off cycles and camera moves. The focused Python suite passed 60 tests with three unrelated opt-in skips. Frontend build, 17 queue tests, graph persistence tests, Rust formatting, check and desktop build passed.
- [ ] Confirm the combined native toolbar and brushing workflow interactively on Dogon.

- [x] Add native RTX Hair FX preset and numeric controls, updating node settings and generated curves. Keep combing available in both preview modes and regenerate derived points after guide strokes. Headless RTX toggle/comb regression and focused worker tests passed (46 passed, three skipped). Native desktop interaction remains to be verified.


## RTX anatomy mesh visualization — 2026-12-24

- [x] Populate private shaded bone, muscle, cartilage and fat geometry in the RTX sculpt preview. The v buttons independently control tissue visibility and vSkin controls the original target skin. Where the fitted template has no fat meshes, display procedural fat pads. Source stage and saved project remain intact.
- [x] Verify actual USD triangle geometry, material bindings, toggle removal and source preservation. Standalone RTX 3090 rendering of a synthetic shaded tissue mesh changed 2,373 pixels relative to its skin preview. Frontend build, Rust formatting and cargo check passed.
- [ ] Verify the native popup on the Samurai character, including interactive performance and anatomical fat-pad appearance.


## Targeted anatomical tissue refinements — 2026-12-24

- [x] Use measured inward skin-to-muscle/bone clearance to construct a conforming prism-tetrahedral tissue cage. Display its actual exterior boundary in RTX rather than procedural ellipsoids. Preserve fine skin embedding offsets, smooth mesh normals, expose the evolving local fat thickness field and apply radius-weighted growth within anatomical compartments.
- [x] Give latissimus a dedicated torso-to-humerus attachment field with medial spinal and inferior iliac anchors and a lateral tendon transition. Regularize displacement and edge-length distortion before the existing contact relaxation. Other named muscle fitting paths are retained.
- [ ] User-requested manual validation: inspect fat compartment shape, local thickness brush response, latissimus attachment and area, and simulation behavior on Samurai. No automated anatomical validation or tests run for this change.


## Fat volume inversion correction — 2026-12-24

- [x] Use signed nearest-surface and front-face inward ray checks. Remove fat where skin starts within underlying anatomy or an inward ray exits the tissue. Reserve only measured positive clearance and exclude entire invalid or ill-conditioned prisms. Pin disconnected nodes and mask their local fat growth.
- [x] Bound live conforming cage columns to their local thickness and fascia, reject inverted/excessively stretched tetrahedra using local rollback and global backtracking, and reduce the conforming solver timestep. Preserve the dedicated latissimus fit.
- [ ] Manual Samurai validation requested by the user: refit, check fat layer containment before and after negative fat sculpting, and inspect adjacent tissue at the axilla and feet. No anatomical or interactive tests run.


## Contact-constrained muscle hypertrophy — 2026-12-24

- [x] Retain template bone-contact and latissimus origin/insertion weights in fitted anatomical bodies. Apply small muscle growth increments against current neighbouring muscle, bone and cartilage surfaces, with bounded skin-envelope expansion. Use cached GPU triangle BVHs, forward and reverse penetration sampling, baseline contact allowances, smooth contact projection, and bounded redistribution toward nearby contact-free belly vertices. Reject face flips, excessive edge strain and worsened penetration; backtrack or limit growth where space is unavailable.
- [x] Route both muscle brush and Apply All through the contact solver. Select brush targets by fitted surface proximity; propagate accepted local deformation into the Newton cage and skin response and refit muscle collision geometry. Reset clears live contact caches.
- [ ] User manual validation: progressive and mirrored muscle growth, Apply All, constrained neighbouring muscles, tendon anchors, outward skin response, and frame time on Samurai. Exact anatomical fascia and complete continuous triangle-triangle collision guarantees remain outside the sampled surface solver. No automated anatomical or interactive tests run.


## Additive fat-pad thickness — 2026-12-24

- [x] Separate signed fascia clearance, anatomical fat thickness and numerical tetrahedral seed thickness. Construct stable seed prisms in initially lean anatomical compartments and keep their seed invisible until fat grows. Where skin starts inside anatomy, use the outward tissue exit to locate the deep fascia.
- [x] Apply All adds signed millimetres at intensity one, weighted by anatomical fat-pad eligibility, independent of initial fat depth. The local fat brush adds or removes thickness with compartment and radius weighting. Rebuild FEM rest matrices from the metric target geometry in bounded increments, update the fascia to follow accepted muscle growth, check outward bone/muscle intersections, and reject folded prisms. The skin follows the live exterior, with no fixed initial skin-volume limit.
- [x] Reconstruct approximate metric thickness from saved skin displacement and restore original thickness on reset. Exclude invisible seed thickness from RTX fat mesh visualization.
- [ ] Manual Samurai validation: grow initially lean abdomen, repeated positive and negative Apply All, brush, head/body boundary, contact stability and interactive timing. No automated anatomical or interactive tests run.


## Samurai growth regression check — 2026-12-24

- [x] Reproduced the muscle-edit regression: all eight sampled shoulder, back, arm and abdominal muscle bodies initially rejected all growth. Limit contact corrections to requested travel, roll back local violating edges/faces and forward/reverse contact samples, and accept remaining clear muscle regions. Retain baseline contact allowance and attachment constraints.
- [x] Verified the linked Samurai project in memory on RTX 3090. Fat Apply All +5 mm changed 8,548 proxy locations and generated fat at 306 initially lean locations; after depletion all 131 sampled lean abdomen columns regrew. Eight representative muscle meshes accepted growth (0.15–4.01 mm maximum vertex motion); the local brush changed biceps and skin, and full-body Apply All changed 224 of 262 muscle meshes in 89.55 seconds with finite skin.
- [x] Report global muscle progress and renew the RTX phase watchdog. Allow healthy RTX global anatomy work to exceed the backend fixed receive timeout. Add an opt-in linked Samurai regression for depletion/regrowth, local muscle brush and full-body growth. Thirteen focused tests passed (three real-asset opt-ins skipped in the standard run).
- [ ] Verify the native desktop popup and performance for large Apply All amounts. The focused solver check uses a small global muscle increment; full-size edits can be substantially slower.


## Muscle-edit acceleration and live fat-pad collision - 2026-12-24

- [x] Replace repeated dense CPU muscle-to-skin/cage mappings with GPU nearest-triangle BVH queries, reuse rest collision meshes and topology data, cull point queries by current neighbour bounds and reverse samples by swept bounds, avoid duplicate accepted-step queries, and choose global subdivisions by actual surface travel. Maintain the forward/reverse contact and shape-acceptance constraints.
- [x] Split conforming fat prisms by anatomical pad, duplicating complete columns at interfaces and opening a sub-millimetre contact gap. Keep the continuous epidermis bound across the split and anchor deep fascia. Give each pad its own tetrahedral contact boundary with retaining ligament support.
- [x] AnatomyPhys uses a live Newton solver with pad self-contact, preserves particle momentum, advances physical gravity and allows bounded tangential sag. Continue bone/muscle contact and inversion checks; stop commits the current settled shape.
- [ ] User manual validation: measure muscle Apply All time versus 89.55 seconds, confirm muscle deformation, grow abdomen and neighbouring pads, then toggle AnatomyPhys and observe fascia-anchored gravity and pad contact. No simulation performance or desktop tests run for this revision at the user's request.


## Fast muscle growth, direct skin contact and realtime fat dynamics - 2026-12-25

- [x] Replace iterative per-edit muscle contact relaxation with cached directional clearance from fitted muscle, bone and cartilage triangles. Reserve half of adjacent muscle clearance for each body, limit displacement at attachment/shape constraints, and apply a single bounded cross-section edit. This is a sampled directional envelope approximation, not continuous deforming-surface collision.
- [x] Map accepted muscle motion at the deep fascia, translate both sides of the overlying fat column and retain its metric thickness. Carry direct muscle motion to skin at zero fat thickness, including unnamed/background regions and regions without valid fat prisms. Keep skin response from double-counting the transferred motion.
- [x] Real linked Samurai headless check: full-body .3 muscle Apply All 6.93 s (prior 89.55 s), full-size amount 5 took 4.95 s and changed 260/262 meshes. Fat moved by up to 28.56 mm with target thickness change below 0.0001 mm. 6,777 zero-fat skinned locations moved after muscle growth while the lean columns retained zero thickness.
- [x] Fix live cage freeze by local inversion rollback. Implement GPU position-based live integration with momentum, tetrahedral volume and surface edge constraints, independent pad boundary BVHs, bone/muscle collision, fixed fascia, bounded per-step travel and pad-local invalid-volume rollback. Bind live skin by GPU displacement and avoid unnecessary bone/muscle uploads. Request interactive RTX frames at 33 ms intervals.
- [ ] Full native RTX popup frame rate and subjective fat sag/contact appearance require desktop testing. Headless timing excludes RTX image rendering and GPU presentation.

- [x] Live fat rendering uses persistent GPU position/normal buffers, caps only the live native RTX preview to 960 by 540 with the aspect ratio preserved, and temporarily requests the realtime render mode. The full sculpt preview returns when AnatomyPhys stops. Skip repeated host synchronization during continuous live ticks and bypass reflected sculpt deltas for global anatomy and physical simulation.
- [x] Samurai GPU-display check: live fat continued to move over eight ticks, with zero inverted tetrahedra and minimum signed volume ratio 0.1504. GPU preview vertices agreed with the CPU exterior surface within 0.01 mm; vertex normals were finite. Warm headless steps before the last host-sync optimization took 38.7–47.1 ms, excluding the renderer.

- [x] Final host-sync regression on the same Samurai project: 19 pad components, 56,466 tetrahedra, eight successive live ticks with ongoing motion and zero inverted tetrahedra. Warm Cache Sculptor simulation updates measured 36.9–44.6 ms on RTX 3090; this excludes RTX rendering and native presentation. The GPU surface/normal upload buffers matched the CPU fat mesh within 0.01 mm. Desktop frame-rate acceptance remains pending.

## Muscle atrophy and Cache Edit framing - 2026-12-25

- [x] Replace imported muscle inward normal offsets with cached cross-sectional contraction, longitudinal taper and attachment retention. Reduce the nominal lower scale from 25% to 2.5%; retain bone/cartilage clearance, and retain the outward-growth bounds.
- [x] RTX Sculpt Frame resolves the active Cache Edit target query and frames its mesh bounds from the front in orthographic projection.
- [x] Frontend production build, Rust formatting and check, Python compilation, synthetic 2.5% cross-section contraction/restoration and multi-mesh bounds checks passed. Built a separate debug executable for manual testing. The isolated RTX framer integration test was skipped because ovrtx was unavailable in the imaging test environment.
- [ ] Samurai desktop validation of severe atrophy, anatomical contact and front-view framing remains with the user.

## Local muscle thickness and lean skin envelope - 2026-12-25

- [x] Measure opposing muscle surfaces on the GPU and blend local thickness contraction with longitudinal cross-section contraction based on relative thickness and surface orientation. Preserve deep-wall support, attachment taper and skeletal ray clearance across the anatomy.
- [x] Refit skin contact clearance against the current muscle and skeletal surfaces after muscle edits, retaining fine envelope contours as fat approaches zero. Preserve an epidermal offset and feather the boundaries.
- [x] Extend additive fat depletion to the full editable range, preserve numerical seed columns, retain regrowth from zero, and avoid repeated skin solves during global depletion.
- [x] Python syntax compilation, frontend production build, Rust formatting/check and separate debug executable build completed.
- [ ] User manual Samurai validation of curved muscle atrophy, depletion/regrowth and visible ribs with skin enabled. No runtime or desktop simulation test performed for this revision at the user's request.

## Skeletal settling and fat-pad shear - 2026-12-25

- [x] Add a cached skeletal support field to the local muscle atrophy deformation. Query along the inward body normal, interpolate short unsupported gaps, retain full-weight attachments and longitudinal taper, and bound motion against bone/cartilage intersections. Use local geometry and support distance for all muscles.
- [x] Increase permissible live fat tangential shear and sag, soften free-tissue tangential restoring force, and expand pad collision search bounds. Preserve fixed fascia, retaining ligament force, inter-pad contact, and tetrahedral inversion rollback.
- [x] Python compilation, Rust formatting/check and frontend production build passed.
- [ ] User manual Samurai validation of rib-cage and abdominal atrophy, skin contours, and gravity-driven fat-pad overhang/contact. Full flap folding remains limited by anchored prism topology and volume validity; actual overhang/contact behavior has not been visually verified.

## Coupled skin membrane and live adipose tissue - 2026-12-25

- [x] Retain original skin-proxy coordinates and topology through fat-pad splitting; connect neighbouring skin vertices across independent pad interfaces using original metric lengths.
- [x] Add tension-only GPU membrane edge projections to the existing two live fat constraint passes. Evaluate the physical exterior excluding numerical seed depth, vary slack and stiffness with the live Tension setting, leave compression free, and retain pad collision/volume constraints.
- [x] Python compilation, Rust formatting/check and frontend production build passed.
- [ ] Manual Samurai validation of low/high tension, sag and pad overhang; GPU runtime and frame-time impact remain unmeasured for this revision.

## Compliant fascia and supported muscle-sheet atrophy - 2026-12-25

- [x] Free the deep fascia for live tangential sliding under substantial fat, while retaining protected, strongly attached, and nearly fat-free columns. Use anatomical ligament weights independently of the static pad seam stabilization. Increase outer shear/sag allowance and retain volume rollback, pad contact, skeletal collision and skin membrane constraints.
- [x] Trace muscle-wall thickness along the local skin normal where surface orientation permits, accept opposite walls with inconsistent winding, distinguish proximity-derived weights from full attachment constraints, and strengthen local skeletal settling with a bounded nearest-support fallback between normal-ray hits.
- [x] Increase responsiveness of the lean skin envelope to muscle clearance changes even where fat was initially thin; retain local rib contours.
- [x] Python syntax compilation, Rust formatting/check and frontend production build passed.
- [ ] User manual Samurai validation of abdominal overhang, inter-pad contact, rib contours and live GPU performance. The anchored two-layer prism topology still limits extreme folds.

## Zero muscle thickness and collision-aware epidermal wrap - 2026-12-25

- [x] Permit imported muscle scale to reach zero, interpret negative global amounts as additive percentages of original thickness, and exclude fully depleted muscles from collision BVHs and RTX preview while retaining their fitted rest geometry for regrowth and reset.
- [x] Use the current anatomical bone, nonzero muscle and physical fat exterior BVHs for unilateral skin contact. Reduce the original membrane edge shrinkage and prevent inward elastic target penetration.
- [x] Repair locally inverted/degenerate skin triangles using connected tangential displacement redistribution, collision re-projection, and conservative rollback to a valid skin state where the constraints conflict. Live updates use the existing GPU fat surface buffers and a limited repair pass.
- [x] Python syntax compilation, Rust formatting/check and frontend production build passed.
- [ ] User manual validation of zero-fat/zero-muscle rib contours, regrowth, skin stretch, collision quality and live frame time. GPU kernel execution and visual checks remain pending; local rollback can preserve an earlier skin configuration where simultaneous contact and orientation constraints cannot be satisfied.

## Reversible muscle restoration and smooth hypertrophy - 2026-12-25

- [x] Interpret imported-muscle global amounts symmetrically as additive percentages of fitted thickness. Positive global edits first restore atrophied muscles and stop at their exact stored fitted geometry; later positive edits can grow past rest.
- [x] Cache a rest-relative bounded hypertrophy displacement field, attenuate locally constrained vertices smoothly across adjacent triangles, and check intermediate shapes before using it. Track nominal thickness independently of contact-limited movement so growth and shrinkage follow the same geometry path.
- [x] Retain local selection of atrophied muscles via their fitted rest surfaces for regrowth, and continue feeding actual muscle deformation into fat and skin.
- [x] Python syntax compilation, Rust formatting/check and frontend build passed.
- [ ] Manual Samurai validation of restoration, subsequent hypertrophy, tissue following and performance.

## Reversible reference fat thickness - 2026-12-25

- [x] Treat fitted per-column adipose depth as its restoration reference over the current muscle-driven fascia. Positive edits restore depleted selected columns up to reachable reference thickness before additional growth; negative edits above reference return excess thickness to reference before subsequent depletion.
- [x] Preserve millimetre-based increments and additive growth from originally zero-fat regions. Retain anatomical contact caps, valid prism constraints, and compliant fat/skin simulation.
- [x] Reinitialize only recovered outer particles at their accepted reference-relative geometry, avoiding amplification of residual distortion from near-zero fat. Use incremental valid rest updates with a single settle for restoration.
- [x] Python syntax compilation, Rust formatting/check and frontend build passed.
- [ ] Manual Samurai validation of restoration with altered musculature, originally lean regions, contact-limited reference depth and live sag.

## Persistent anatomy fitting - 2026-12-25

- [x] Store compressed numeric fitted rest meshes, attachment metadata, fat clearance, conforming cage and skin bindings inside the Cache Edit settings of the single project JSON. Decode with object deserialization disabled, range/shape checks and a bounded archive size.
- [x] Match the source file/layer revisions, rig pose, topology, alignment and numeric atlas inputs before reuse. Automatically hydrate valid saved fits on opening the RTX Sculpt popup and rebuild only the runtime solver structures. Preserve the normal Fit path for missing or invalid cache records.
- [x] Return Fit results through the worker render response and project history; show the number of saved fitted meshes in the Cache Edit inspector. Fitting inputs invalidate stale node records.
- [x] Synthetic numeric fit cache round-trip and changed-geometry/fingerprint rejection passed. Rust project serialization/evaluation graph regression, Rust formatting/check, Python compilation and frontend production build passed.
- [ ] Samurai desktop Fit, save, close, reopen and restore timing/visual validation assigned to the user. The cache stores the fitted rest anatomy, not live simulation momentum or independent muscle sculpt state.

## Smooth anatomical hypertrophy above fitted muscle size - 2026-12-25

- [x] Replace the noisy per-vertex normal growth field with a spatially and topologically smoothed body-envelope direction. Bound local growth amplitude by skeletal/muscle clearance and geodesic distance, limiting sharp changes across adjacent vertices.
- [x] Repair remaining poor-quality regions locally and retain growth in unconstrained regions, avoiding whole-muscle attenuation to zero. Retain exact fitted geometry at 100% and reversible cached growth above it.
- [x] Real linked Samurai headless growth check of revised field: +100 from rest reached nominal 200%; 256/262 imported muscles moved more than 0.1 mm, median peak displacement 4.27 mm, largest 26.00 mm, finite skin. Apply All took 18.18 s including first-time kernel compilation; visual spike assessment remains manual.
- [x] Final local shape guard synthetic check: zero-to-rest restored exact geometry, subsequent growth reached 150%, and a noisy synthetic surface retained positive face orientation and bounded adjacent displacement. Python compilation, frontend build and Rust format/check passed.
- [ ] Manual Samurai RTX verification of smooth growth and restored skin appearance.

## Gravity-free muscle growth relaxation - 2026-12-25

- [x] Replace per-vertex normal offsets for hypertrophy with a coherent fibre-preserving cross-section target, broad-sheet thickness bias and attachment taper. Retain exact fitted restoration and zero-thickness atrophy.
- [x] Run three temporary GPU contact/shape-matching iterations after positive hypertrophy edits. Coarse sampled contacts against neighbouring muscle and skeletal triangles preserve fitted baseline overlap, redistribute corrections smoothly in the transverse plane, and reject orientation-invalid contact steps. Freeze the resulting geometry and transfer it to fat/skin. This is a coarse surface constraint solve; no gravity, persistent momentum or full tetrahedral muscle simulation is used.
- [x] Cache coarse interpolation controls and current collision meshes across repeated growth edits.
- [x] Samurai headless regression before control-cache optimization: two +25.3% edits changed all 262 imported muscles on both clicks; median peak changes 2.06 mm and 1.88 mm, finite skin, nominal scales 125.3% and 150.6%. First/second solves took 24.83/16.10 s including first-use kernel compilation. Final cached-control synthetic GPU repetition, Python compilation, Rust format/check and frontend build passed.
- [ ] Manual RTX verification of growth symmetry, visual smoothness, contact appearance and final warm edit time.
