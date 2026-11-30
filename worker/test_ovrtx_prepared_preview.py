import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call


@unittest.skipUnless(importlib.util.find_spec("ovrtx"), "Requires the isolated RTX Python runtime")
class PreparedPreviewTests(unittest.TestCase):
    def test_resize_updates_the_retained_stage_between_renderers(self):
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        events = Mock()
        viewport.stage = events.stage
        viewport.renderer = events.renderer
        viewport.ordinal = 4
        viewport._write_viewport_resolution = events.write_resolution
        viewport._ensure_initialized = events.initialize
        viewport._cuda_readback_cache = {}

        viewport._resize_populated_stage(960, 540, reset_path_tracing=True)

        self.assertIs(viewport.stage, events.stage)
        self.assertEqual(viewport._viewport_resolution_override, (960, 540))
        self.assertEqual(events.mock_calls, [
            call.renderer.detach_ovstage(),
            call.renderer.destroy(),
            call.write_resolution(reset_path_tracing=True),
            call.stage.advance_write_floor(5),
            call.stage.advance_write_floor().wait(),
            call.initialize(),
        ])

    def test_hdr_revision_changes_only_the_dependent_preview(self):
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        with tempfile.TemporaryDirectory() as folder:
            blend = Path(folder) / "source.blend"
            texture = Path(folder) / "environment.hdr"
            blend.write_bytes(b"geometry")
            texture.write_bytes(b"lighting")
            source = {
                "targetNodeId": "source",
                "nodes": [{"id": "source", "operation": "blender", "nativeProjectDependencyId": "blend"}],
                "edges": [],
                "dependencies": [{"id": "blend", "path": str(blend)}],
            }
            lighting = {
                "targetNodeId": "hdri",
                "nodes": [*source["nodes"], {"id": "hdri", "operation": "hdri"}],
                "edges": [{"source": "source", "target": "hdri"}],
                "dependencies": [*source["dependencies"], {"id": "texture", "path": str(texture)}],
            }
            request = {"cameraSession": "project"}
            source_key = viewport._prepared_preview_key(source, "source", request, 640, 360)
            lighting_key = viewport._prepared_preview_key(lighting, "lighting", request, 640, 360)
            texture.write_bytes(b"new lighting")
            self.assertEqual(viewport._prepared_preview_key(source, "source", request, 640, 360), source_key)
            self.assertNotEqual(viewport._prepared_preview_key(lighting, "lighting", request, 640, 360), lighting_key)
            self.assertIsNone(viewport._prepared_preview_key(source, "source", {"preparedPreview": False}, 640, 360))
            blend.write_bytes(b"new geometry")
            self.assertNotEqual(viewport._prepared_preview_key(source, "source", request, 640, 360), source_key)

    def test_referenced_asset_changes_and_missing_snapshots_evict_cached_previews(self):
        from ovrtx_worker import OvrtxViewport
        from usd_graph import preview_dependency_revisions

        viewport = object.__new__(OvrtxViewport)
        viewport.temp_usd_cache = {}
        viewport.temp_usd_path = None
        with tempfile.TemporaryDirectory() as folder:
            asset = Path(folder) / "shader.png"
            snapshot = Path(folder) / "preview.usdc"
            snapshot.write_bytes(b"preview")
            entry = {"path": str(snapshot), "revisions": preview_dependency_revisions(extra_paths=[str(asset)])}
            viewport.temp_usd_cache["preview"] = entry
            population = Mock()
            viewport._retained_population = (str(snapshot), population, 1)
            self.assertIs(viewport._lookup_prepared_preview("preview"), entry)
            asset.write_bytes(b"created")
            self.assertIsNone(viewport._lookup_prepared_preview("preview"))
            self.assertFalse(snapshot.exists())
            population.destroy.assert_called_once_with()
            self.assertIsNone(viewport._retained_population)
            self.assertFalse(viewport.temp_usd_cache)

    def test_replacing_renderer_population_keeps_prepared_snapshots_until_reload(self):
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        viewport.stage_pool = {}
        viewport.temp_usd_path = None
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "preview.usdc"
            snapshot.write_bytes(b"preview")
            viewport.temp_usd_cache = {"preview": {"path": str(snapshot), "revisions": ()}}
            viewport._flush_stage_pool(keep_prepared=True)
            self.assertIsNotNone(viewport._lookup_prepared_preview("preview"))
            viewport._flush_stage_pool()
            self.assertFalse(snapshot.exists())
            self.assertIsNone(viewport._lookup_prepared_preview("preview"))

    @unittest.skipUnless(
        os.environ.get("ORCHFLOW_TEST_RTX_CAMERA") == "1",
        "Requires headless RTX rendering on a supported GPU",
    )
    def test_light_driver_preserves_live_camera_after_snapshot_replay(self):
        import base64
        import io

        import numpy as np
        from PIL import Image
        from ovrtx_worker import OvrtxViewport

        sample = Path(__file__).resolve().parents[1] / "samples" / "layered.usda"
        graph = {
            "targetNodeId": "light",
            "nodes": [
                {"id": "source", "operation": "source", "inputDependencyId": "asset"},
                {"id": "light", "operation": "light", "lightOverrides": [
                    {"lightPath": "/Scene/Lights/Key", "mode": "create",
                     "lightType": "DistantLight", "intensity": 200},
                ]},
            ],
            "edges": [{"id": "scene", "source": "source", "target": "light"}],
            "dependencies": [{"id": "asset", "path": sample.as_posix()}],
            "proceduralGraph": {
                "nodes": [
                    {"id": "value", "data": {"kind": "global_input", "variableId": "power"}},
                    {"id": "output", "data": {"kind": "parameter_output", "targetNodeId": "light",
                                             "parameter": "lightIntensityScale"}},
                ],
                "edges": [{"id": "driver", "source": "value", "target": "output"}],
            },
            "globalValues": {"power": 1},
        }
        request = {
            "graph": graph, "width": 160, "height": 120, "ovrtxMode": "pathTracing",
            "maxSamples": 2, "materials": "scene", "cameraSession": "light-camera", "yaw": 35,
        }

        def pixels(response):
            data = response["image"].split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(data))) as image:
                return np.asarray(image).astype(float)

        viewport = OvrtxViewport()
        base = viewport.render(request)
        stage = viewport.stage
        request.update(yaw=-55, panX=0.3)
        moved = viewport.render(request)
        graph["globalValues"]["power"] = 1.01
        edited = viewport.render(request)
        self.assertEqual(edited["updateKind"], "light-delta-fast")
        self.assertIs(viewport.stage, stage)
        self.assertEqual(edited["viewProjection"], moved["viewProjection"])

        # Render the same light edit with an explicit camera write for comparison.
        viewport.last_camera_key = None
        reference = pixels(viewport.render(request))
        wrong_view_distance = np.abs(pixels(base) - reference).mean()
        self.assertGreater(wrong_view_distance, 1)
        self.assertLess(np.abs(pixels(edited) - reference).mean(), wrong_view_distance * 0.25)

    def test_procedural_frame_reuse_requires_static_stage_and_matching_render_settings(self):
        from ovrtx_worker import OvrtxViewport
        from pxr import Sdf, Usd

        viewport = object.__new__(OvrtxViewport)
        viewport.current_usd_stage = Usd.Stage.CreateInMemory()
        suffix = ":materials:scene:mode:pathTracing"
        viewport.last_suffix = ":frame:1" + suffix
        graph = {"nodes": [{"id": "source", "operation": "source"}], "dependencies": []}
        viewport.last_graph = graph
        raw_graph = {
            **graph,
            "proceduralGraph": {"nodes": [{"id": "frame", "data": {"kind": "frame_input"}}]},
        }
        self.assertTrue(viewport._can_reuse_procedural_frame(raw_graph, graph, ":frame:2" + suffix))
        self.assertFalse(viewport._can_reuse_procedural_frame(graph, graph, ":frame:2" + suffix))
        self.assertFalse(viewport._can_reuse_procedural_frame(raw_graph, graph, ":frame:2:materials:solid"))
        animated = viewport.current_usd_stage.DefinePrim("/Animated")
        animated.CreateAttribute("drive", Sdf.ValueTypeNames.Float).Set(1.0, 2.0)
        self.assertFalse(viewport._can_reuse_procedural_frame(raw_graph, graph, ":frame:2" + suffix))
