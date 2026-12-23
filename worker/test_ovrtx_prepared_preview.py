import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call


@unittest.skipUnless(importlib.util.find_spec("ovrtx"), "Requires the isolated RTX Python runtime")
class PreparedPreviewTests(unittest.TestCase):
    def test_anatomy_overlay_switches_from_cached_head_to_active_body(self):
        from collections import OrderedDict
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from pxr import Usd
        import cache_edit
        from ovrtx_worker import OvrtxViewport

        stage = Usd.Stage.CreateInMemory()
        viewport = object.__new__(OvrtxViewport)
        viewport.current_usd_stage = stage
        viewport.last_camera_basis = {"origin": [0, 0, -2], "forward": [0, 0, 1],
                                      "right": [1, 0, 0], "up": [0, 1, 0],
                                      "orthographic": True, "ortho_half_height": 1.0}
        head_path = "/Scene/MetaHuman/Head/head_lod0_mesh_0"
        body_path = "/Scene/MetaHuman/Body/body_lod0_mesh_0"
        def session(height):
            bone = SimpleNamespace(kind="bone", verts=np.array([[-.1,height,.0],[.1,height,.0],[0,height+.1,.0]], dtype=np.float32),
                                   tris=np.array([[0,1,2]], dtype=np.int32))
            return SimpleNamespace(anatomy_atlas=object(), proxy_target=4000,
                                   newton_tissue=SimpleNamespace(ecorche_bodies=[bone]),
                                   _ecorche_settings=lambda cfg: (None, (0,0,0), (1,1,1)))

        head, body, stale = session(.55), session(-.65), session(.55)
        sessions = OrderedDict([((id(stage), head_path, 1., "layer"), head),
                                ((id(stage), body_path, 1., "layer"), body),
                                ((id(stage), body_path, 0., "layer"), stale),
                                ((id(stage), body_path, 1., "old"), stale)])
        cfg = {"targetQuery": head_path, "activeLayerId": "layer"}
        graph = {"targetNodeId":"cache", "nodes":[{"id":"cache", "operation":"cache_edit", "cacheEdit":cfg}]}
        request = {"frame": 1., "activeCacheEditNodeId":"cache"}
        pixels = np.zeros((64,64,4), dtype=np.uint8)
        with patch.object(cache_edit, "_CACHE_SESSIONS", sessions):
            viewport._current_render_graph = graph
            head_image = viewport._composite_ecorche_overlay(pixels, {"bone":True}, 64, 64, request)
            self.assertTrue(np.any(head_image[:32]))
            self.assertFalse(np.any(head_image[32:]))
            cfg["targetQuery"] = body_path
            self.assertEqual(viewport._active_anatomy_sessions(request)[0], [body])
            body_image = viewport._composite_ecorche_overlay(pixels, {"bone":True}, 64, 64, request)
            self.assertFalse(np.any(body_image[:32]))
            self.assertTrue(np.any(body_image[32:]))
            cfg["targetQuery"] = "/Scene/unprepared_skin"
            self.assertFalse(np.any(viewport._composite_ecorche_overlay(pixels, {"bone":True}, 64, 64, request)))

    def test_popup_hover_only_reuses_registered_matching_anatomy_frame(self):
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        viewport.render_graphs = {"body-scene": {}}
        request = {"graphKey":"body-scene", "activeCacheEditNodeId":"cache", "frame":1,
                   "popupHoverOnly":True, "popupSkipImage":True, "ecorcheVis":{"bone":True}}
        viewport._popup_clean_key = viewport._popup_preview_key(request)
        self.assertTrue(viewport._can_reblit_cloth_popup(request))
        self.assertFalse(viewport._can_reblit_cloth_popup({**request, "graph":{"nodes":[]}}))
        self.assertFalse(viewport._can_reblit_cloth_popup({**request, "ecorcheVis":{"muscle":True}}))
        self.assertFalse(viewport._can_reblit_cloth_popup({**request, "frame":2}))
        viewport.render_graphs.clear()
        self.assertFalse(viewport._can_reblit_cloth_popup(request))

    def test_popup_hover_reblit_keeps_anatomy_pixels_and_returns_popup_encoding(self):
        import numpy as np
        import warp as wp
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        viewport._ensure_initialized = Mock()
        viewport.render_graphs = {"body-scene": {}}
        viewport.native_popup = Mock()
        viewport.native_popup.is_open.return_value = True
        viewport.native_popup.present_cuda.return_value = True
        viewport.native_popup._canvas_size = (64, 64)
        background = np.zeros((64, 64, 4), dtype=np.uint8)
        background[32:, 20:24, :3] = (240, 236, 215)
        viewport._popup_clean_u8 = wp.array(background, device="cpu")
        viewport._popup_clean_meta = (64, 64, 0)
        request = {"popupMode": "cloth", "graphKey": "body-scene", "nativePopup": True, "popupHoverOnly": True,
                   "popupSkipImage": True, "popupTool": "orbit", "ecorcheVis": {"bone": True}}
        viewport._popup_clean_key = viewport._popup_preview_key(request)
        response = viewport.render(request)
        self.assertEqual(response["encoding"], "popup")
        self.assertTrue(response["nativePopupOpen"])
        np.testing.assert_array_equal(viewport._popup_draw_u8.numpy(), background)
        viewport.native_popup.present_cuda.assert_called_once()

        # Hair keeps the Dec 20 native hover response even on a graph change.
        viewport.native_popup.present_cuda.reset_mock()
        response = viewport.render({"popupMode": "hair", "nativePopup": True,
                                    "popupHoverOnly": True, "graphKey": "guide-scene"})
        self.assertTrue(response["reused"])
        self.assertNotIn("encoding", response)
        viewport.native_popup.present_cuda.assert_called_once()

    def test_globalskin_makeup_updates_retained_material_without_graph_or_rig_evaluation(self):
        from copy import deepcopy
        from unittest.mock import patch
        from pxr import Sdf, Usd, UsdGeom
        from globalskin_node import apply_globalskin, globalskin_material_scope
        from ovstage_sync import OvstageSyncEngine
        from ovrtx_worker import OvrtxViewport

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        textures = folder / 'textures'
        textures.mkdir()
        (textures / 'MU_Makeup_MH.png').write_bytes(b'png')
        cfg = {'pluginFolder': str(folder), 'slot': 'head', 'makeupStrength': 0.0}
        source = Usd.Stage.CreateInMemory()
        UsdGeom.Mesh.Define(source, '/Scene/head_mesh')
        apply_globalskin(source, cfg, 'skin')
        path = globalskin_material_scope('skin').AppendChild('GS_head').AppendChild('MtlxMakeup_Amt').AppendProperty('inputs:in2')
        graph = {'targetNodeId': 'skin', 'nodes': [{'id': 'skin', 'operation': 'globalskin', 'globalSkin': cfg}]}
        viewport = object.__new__(OvrtxViewport)
        viewport.current_usd_stage = source
        viewport._sync_engine = OvstageSyncEngine()
        viewport._sync_engine.capture_baseline(source, 0)
        old_delta = Sdf.Layer.CreateAnonymous()
        old_stage = Usd.Stage.Open(old_delta)
        light = old_stage.DefinePrim('/Scene/Key', 'DistantLight')
        light.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(42.0)
        light_path = Sdf.Path('/Scene/Key.inputs:intensity')
        viewport.overlay_path = str(folder / 'initial.usda')
        old_delta.Export(viewport.overlay_path)
        viewport.stage_pool = {}
        def replay(delta):
            path = folder / f'delta-{viewport._apply_material_delta.call_count}.usda'
            delta.Export(str(path))
            viewport.overlay_path = str(path)
        viewport._apply_material_delta = Mock(side_effect=replay)
        for value in (0.8, 0.2, 0.0):
            edited = deepcopy(graph)
            edited['nodes'][0]['globalSkin']['makeupStrength'] = value
            with patch('usd_graph.compile_graph') as compile_graph:
                self.assertTrue(viewport._try_fast_globalskin_makeup(graph, edited, 0))
                compile_graph.assert_not_called()
            self.assertAlmostEqual(viewport.current_usd_stage.GetAttributeAtPath(path).Get(), value * 0.75)
            delta = viewport._apply_material_delta.call_args.args[0]
            self.assertAlmostEqual(delta.GetAttributeAtPath(path).default, value * 0.75)
            self.assertEqual(delta.GetAttributeAtPath(light_path).default, 42.0)
            self.assertAlmostEqual(source.GetAttributeAtPath(path).Get(), 0.0)
            self.assertTrue(viewport._sync_engine.compute_diff(viewport.current_usd_stage, 0).is_noop)
            graph = edited
        edited = deepcopy(graph)
        edited['nodes'][0]['globalSkin']['targetQuery'] = 'body'
        self.assertFalse(viewport._try_fast_globalskin_makeup(graph, edited, 0))

    def test_globalskin_match_feedback_reuses_prepared_stage(self):
        import json
        from copy import deepcopy
        from unittest.mock import patch
        from pxr import Usd, UsdGeom
        from globalskin_node import apply_globalskin
        from ovrtx_worker import OvrtxViewport

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (folder / 'textures').mkdir()
        cfg = {'pluginFolder': str(folder), 'slot': 'head', 'makeupStrength': 0.0}
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Mesh.Define(stage, '/Scene/head_mesh')
        apply_globalskin(stage, cfg, 'skin')
        graph = {'targetNodeId': 'skin', 'nodes': [{'id': 'source', 'operation': 'source'},
                 {'id': 'skin', 'operation': 'globalskin', 'globalSkin': cfg}],
                 'edges': [{'id': 'e', 'source': 'source', 'target': 'skin'}]}
        viewport = object.__new__(OvrtxViewport)
        viewport.current_usd_stage = stage
        viewport.last_graph = graph
        viewport._population_sample = 0
        edited = deepcopy(graph)
        edited['nodes'][1]['globalSkin']['makeupStrength'] = 0.9
        request = {'previewGraph': json.dumps(edited), 'graph': graph, 'frame': 0}
        with patch('usd_graph.compile_graph') as compile_graph:
            result = viewport.prepared_globalskin_matches(request)
            compile_graph.assert_not_called()
        self.assertTrue(result['available'])
        self.assertTrue(result['matches'][0]['bound'])
        edited['nodes'][1]['globalSkin']['targetQuery'] = 'other'
        request['previewGraph'] = json.dumps(edited)
        self.assertEqual(viewport.prepared_globalskin_matches(request), {'available': False})

    def test_points_only_hair_delta_declines_spline_changes(self):
        from ovrtx_worker import OvrtxViewport
        from unittest.mock import patch
        import usd_graph

        viewport = object.__new__(OvrtxViewport)
        viewport._write_hair_points_to_ovstage = Mock()
        before = {"nodes": [{"id": "hair", "operation": "hair", "hair": {"hairLocks": []}}]}
        after = {"nodes": [{"id": "hair", "operation": "hair", "hair": {"hairLocks": [
            {"id": "new-lock", "points": [{"worldPos": [0, 1, 0]}, {"worldPos": [0, 0, 0]}]}
        ]}}]}
        with patch.object(usd_graph, "compile_graph") as compile_graph:
            self.assertFalse(viewport._try_fast_hair_delta(before, after, 1, "hair"))
            compile_graph.assert_not_called()
            viewport._write_hair_points_to_ovstage.assert_not_called()

    def test_output_checks_dependencies_once_and_uses_output_render_settings(self):
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        viewport.render = Mock(return_value={
            "encoding": "rgba", "width": 16, "height": 16,
            "_binary_bytes": bytes(16 * 16 * 4),
            "converged": True, "raySamples": {"current": 8, "target": 8},
        })
        with tempfile.TemporaryDirectory() as folder:
            viewport.render_output({
                "preparedPreview": True,
                "ovrtxMode": "realtime", "maxSamples": 2,
                "outputSettings": {
                    "directory": folder, "name": "output", "mode": "sequence",
                    "frameStart": 3, "frameEnd": 4, "width": 16, "height": 16,
                    "rtxMode": "pathTracing", "samples": 8,
                },
            })
        first, second = [item.args[0] for item in viewport.render.call_args_list]
        self.assertEqual((first["frame"], second["frame"]), (3, 4))
        self.assertTrue(first["checkOutputDependencies"])
        self.assertFalse(second["checkOutputDependencies"])
        for request in (first, second):
            self.assertFalse(request["preparedPreview"])
            self.assertNotIn("reload", request)
            self.assertEqual(request["ovrtxMode"], "pathTracing")
            self.assertEqual(request["maxSamples"], 8)
            self.assertEqual(request["samples"], 1)

    def test_output_waits_for_requested_samples_before_writing_each_frame(self):
        from PIL import Image
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)

        def preview(value, current, converged):
            return {
                "encoding": "rgba", "width": 16, "height": 16,
                "_binary_bytes": bytes([value, 0, 0, 255]) * (16 * 16),
                "converged": converged, "raySamples": {"current": current, "target": 8},
            }

        viewport.render = Mock(side_effect=[
            preview(10, 1, False), preview(20, 4, False), preview(30, 8, True),
            preview(40, 1, False), preview(50, 8, True),
        ])
        with tempfile.TemporaryDirectory() as folder:
            result = viewport.render_output({"outputSettings": {
                "directory": folder, "name": "output", "mode": "sequence",
                "frameStart": 3, "frameEnd": 4, "width": 16, "height": 16,
                "rtxMode": "pathTracing", "samples": 8,
            }})
            for path, expected in zip(result["filesWritten"], (30, 50)):
                with Image.open(path) as image:
                    self.assertEqual(image.getpixel((0, 0))[0], expected)
        requests = [item.args[0] for item in viewport.render.call_args_list]
        self.assertEqual([request["frame"] for request in requests], [3, 3, 3, 4, 4])
        self.assertEqual([request["checkOutputDependencies"] for request in requests], [True, False, False, False, False])

    def test_output_does_not_write_an_unconverged_frame(self):
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        viewport.render = Mock(return_value={"converged": False, "raySamples": {"current": 1}})
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "stalled at 1/8 samples"):
                viewport.render_output({"outputSettings": {
                    "directory": folder, "samples": 8, "rtxMode": "pathTracing",
                }})
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_output_dependency_check_detects_nested_project_edits(self):
        import json
        from ovrtx_worker import OvrtxViewport

        viewport = object.__new__(OvrtxViewport)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "source.sublayer"
            nested = Path(folder) / "pose.sublayer"
            nested.write_text("{}", encoding="utf-8")
            root.write_text(json.dumps({"dependencies": [{"path": str(nested)}]}), encoding="utf-8")
            graph = {"dependencies": [{"path": str(root)}]}
            before = viewport._render_dependency_key(graph, None)
            nested.write_text('{"pose": "changed"}', encoding="utf-8")
            self.assertEqual(viewport._render_dependency_key(graph, None), before)
            after = viewport._render_dependency_key(graph, None, check=True)
            self.assertNotEqual(after, before)
            self.assertEqual(viewport._render_dependency_key(graph, None, check=True), after)

    def test_pose_bake_and_live_upload_keep_mesh_local_units(self):
        import numpy as np
        from pxr import Gf, Usd, UsdGeom, UsdSkel
        from ovrtx_worker import OvrtxViewport

        stage = Usd.Stage.CreateInMemory()
        UsdSkel.Root.Define(stage, "/Scene")
        rig = UsdGeom.Xform.Define(stage, "/Scene/Rig")
        rig.AddScaleOp().Set(Gf.Vec3f(0.01))
        skeleton = UsdSkel.Skeleton.Define(stage, "/Scene/Rig/Skeleton")
        skeleton.CreateJointsAttr(["root"])
        skeleton.CreateBindTransformsAttr([Gf.Matrix4d(1)])
        skeleton.CreateRestTransformsAttr([Gf.Matrix4d(1)])
        animation = UsdSkel.Animation.Define(stage, "/Scene/Rig/Animation")
        animation.CreateJointsAttr(["root"])
        animation.CreateTranslationsAttr().Set([Gf.Vec3f(0)], 1)
        animation.GetTranslationsAttr().Set([Gf.Vec3f(20, 0, 0)], 2)
        animation.CreateRotationsAttr([Gf.Quatf(1)])
        animation.CreateScalesAttr([Gf.Vec3h(1)])
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([animation.GetPath()])

        mesh = UsdGeom.Mesh.Define(stage, "/Scene/Clothing")
        mesh.AddTranslateOp().Set(Gf.Vec3d(0.5, 0, 0))
        mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
        points = [(0, 0, 0), (1000, 0, 0), (0, 1000, 0)]
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        xforms = UsdGeom.XformCache()
        mesh_world = xforms.GetLocalToWorldTransform(mesh.GetPrim())
        rig_world = xforms.GetLocalToWorldTransform(skeleton.GetPrim())
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        binding.CreateGeomBindTransformAttr().Set(mesh_world * rig_world.GetInverse())
        binding.CreateJointIndicesPrimvar(False, 1).Set([0, 0, 0])
        binding.CreateJointWeightsPrimvar(False, 1).Set([1, 1, 1])

        viewport = object.__new__(OvrtxViewport)
        viewport.current_usd_stage = stage
        viewport.stage = object()
        viewport._write_mesh_points_and_normals_to_ovstage = Mock()
        viewport._write_hair_points_to_ovstage = Mock()
        bake = viewport._bake_stage_skel_for_ovstage(stage, 1)
        self.assertIsNotNone(bake)
        np.testing.assert_allclose(np.asarray(mesh.GetPointsAttr().Get(1)), points, atol=1e-4)
        stage.GetSessionLayer().subLayerPaths.remove(bake.identifier)

        expected = np.asarray(points) + [200, 0, 0]
        captured, _ = viewport._compute_skinned_points_map(stage, 2, viewport._ovrtx_skel_bindings)[str(mesh.GetPath())]
        np.testing.assert_allclose(np.asarray(captured), expected, atol=1e-4)
        self.assertTrue(viewport._apply_live_pose_to_ovstage([str(skeleton.GetPath())], 2))
        uploaded = viewport._write_mesh_points_and_normals_to_ovstage.call_args.args[0][0][1]
        np.testing.assert_allclose(np.asarray(uploaded), expected, atol=1e-4)

        from cache_edit import _set_cloth_skin_baked

        cached_cloth = [(240, 0, 0), (1240, 0, 0), (240, 1000, 0)]
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            mesh.GetPointsAttr().Set(cached_cloth, 2)
            _set_cloth_skin_baked(mesh.GetPrim())
        # The renderer still holds the previous skinning queries during live playback.
        self.assertTrue(viewport._apply_live_pose_to_ovstage([str(skeleton.GetPath())], 2))
        uploaded = viewport._write_mesh_points_and_normals_to_ovstage.call_args.args[0][0][1]
        np.testing.assert_allclose(np.asarray(uploaded), cached_cloth, atol=1e-4)

    def test_fast_cache_edit_delta_skins_sculpted_garment_before_ovstage_upload(self):
        import numpy as np
        from pxr import Gf, Usd, UsdGeom, UsdSkel
        import cache_edit as ce
        from ovrtx_worker import OvrtxViewport

        with tempfile.TemporaryDirectory() as td:
            src_path = os.path.join(td, "garment.usda")
            stage = Usd.Stage.CreateNew(src_path)
            root = UsdSkel.Root.Define(stage, "/Rig")
            stage.SetDefaultPrim(root.GetPrim())
            skel = UsdSkel.Skeleton.Define(stage, "/Rig/Skeleton")
            skel.CreateJointsAttr(["root"])
            skel.CreateBindTransformsAttr([Gf.Matrix4d(1)])
            skel.CreateRestTransformsAttr([Gf.Matrix4d(1)])
            anim = UsdSkel.Animation.Define(stage, "/Rig/Pose")
            anim.CreateJointsAttr(["root"])
            anim.CreateTranslationsAttr([Gf.Vec3f(5, 0, 0)])
            anim.CreateRotationsAttr([Gf.Quatf(1)])
            anim.CreateScalesAttr([Gf.Vec3h(1)])
            UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
            UsdSkel.BindingAPI.Apply(root.GetPrim()).CreateSkeletonRel().SetTargets([skel.GetPath()])

            cloth = UsdGeom.Mesh.Define(stage, "/Rig/Cloth")
            rest_pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            cloth.CreatePointsAttr(rest_pts)
            cloth.CreateFaceVertexCountsAttr([3])
            cloth.CreateFaceVertexIndicesAttr([0, 1, 2])
            binding = UsdSkel.BindingAPI.Apply(cloth.GetPrim())
            binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
            binding.SetRigidJointInfluence(0, 1.0)
            stage.GetRootLayer().Save()

            cloth_path = "/Scene/Rig/Cloth"
            delta_raw = np.array([[0.0, 0.25, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
            encoded = ce.encode_mesh_delta(delta_raw)
            prev_graph = {
                "dependencies": [{"id": "d1", "path": src_path}],
                "nodes": [
                    {"id": "n1", "operation": "source", "inputDependencyId": "d1"},
                    {"id": "n2", "operation": "cache_edit", "cacheEdit": {
                        "targetQuery": cloth_path, "simEnabled": False, "layers": [],
                    }},
                ],
                "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
                "targetNodeId": "n2",
            }
            next_graph = {
                **prev_graph,
                "nodes": [
                    prev_graph["nodes"][0],
                    {"id": "n2", "operation": "cache_edit", "cacheEdit": {
                        "targetQuery": cloth_path, "simEnabled": False,
                        "layers": [{"id": "drape-to-pose", "name": "Drape to Pose", "enabled": True,
                                    "mode": "allFrames", "weight": 1.0, "deltas": {cloth_path: encoded}}],
                    }},
                ],
            }

            viewport = object.__new__(OvrtxViewport)
            viewport.current_usd_stage = None
            viewport.stage = object()
            viewport._write_mesh_points_and_normals_to_ovstage = Mock()
            viewport._write_hair_points_to_ovstage = Mock()
            viewport._invalidate_stage_pool_entries = Mock()

            self.assertTrue(viewport._try_fast_cache_edit_delta(prev_graph, next_graph, 0.0))
            # Must NOT push raw unskinned rest points via _write_hair_points_to_ovstage for a skinned mesh.
            for call_args in viewport._write_hair_points_to_ovstage.call_args_list:
                for path, _pts in call_args.args[0]:
                    self.assertNotEqual(path, cloth_path)
            # Must upload skinned points (translated by +5 in X) plus the +0.25 Y sculpt delta.
            viewport._write_mesh_points_and_normals_to_ovstage.assert_called_once()
            mesh_updates = dict((p, pts) for p, pts, _nrm in viewport._write_mesh_points_and_normals_to_ovstage.call_args.args[0])
            self.assertIn(cloth_path, mesh_updates)
            expected = np.asarray(rest_pts, dtype=np.float32) + delta_raw + np.array([5.0, 0.0, 0.0], dtype=np.float32)
            np.testing.assert_allclose(np.asarray(mesh_updates[cloth_path]), expected, atol=1e-4)

    def test_material_replay_reuploads_unchanged_pose_and_attached_hair(self):
        from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
        from ovrtx_worker import OvrtxViewport
        from ovstage_sync import OvstageSyncEngine

        stage = Usd.Stage.CreateInMemory()
        mesh = UsdGeom.Mesh.Define(stage, "/Head")
        points = Vt.Vec3fArray([(0, 1, 0), (1, 1, 0), (0, 1, 1)])
        mesh.CreatePointsAttr().Set(points)
        hair = UsdGeom.BasisCurves.Define(stage, "/Hair")
        hair.CreatePointsAttr().Set(Vt.Vec3fArray([(0, 1, 0), (0, 2, 0)]))
        hair.GetPrim().CreateRelationship("sublayer:surfaceBinding:mesh").SetTargets([Sdf.Path("/Head")])
        shader = UsdShade.Shader.Define(stage, "/Skin")
        weight = shader.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        weight.Set(0.3)

        viewport = object.__new__(OvrtxViewport)
        viewport._sync_engine = OvstageSyncEngine()
        viewport._sync_engine.capture_baseline(stage, 0, skinned_points_map={"/Head": points})
        weight.Set(0.5)
        viewport.stage = object()
        viewport.stage_pool = {}
        viewport.temp_usd_path = "prepared.usdc"
        viewport._transform_overlay_layer = None
        viewport._last_fog_state = (None, "Y", False)
        viewport._cache_stage_skel_bindings = Mock(return_value={})
        viewport._compute_skinned_points_map = Mock(return_value={"/Head": (points, None)})
        events = Mock()
        viewport._apply_material_delta = events.reopen
        viewport._write_mesh_points_and_normals_to_ovstage = events.mesh_points
        viewport._write_hair_points_to_ovstage = events.hair_points

        self.assertTrue(viewport._try_unified_stage_diff_sync(
            stage, {}, {}, {}, "outline", "graph", "static", "suffix", None, False,
        ))
        self.assertEqual([event[0] for event in events.mock_calls], ["reopen", "mesh_points", "hair_points"])
        self.assertEqual(events.mesh_points.call_args.args[0], [("/Head", points, None)])
        self.assertEqual(events.hair_points.call_args.args[0][0][0], "/Hair")

    def test_material_delta_keeps_visibility_from_earlier_stage_diff(self):
        from pxr import Sdf, Usd, UsdGeom, UsdShade
        from ovrtx_worker import OvrtxViewport
        from ovstage_sync import OvstageSyncEngine

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        stage = Usd.Stage.CreateInMemory()
        cube = UsdGeom.Cube.Define(stage, "/Cube")
        visibility = cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        roughness = UsdShade.Shader.Define(stage, "/Shader").CreateInput("roughness", Sdf.ValueTypeNames.Float)
        roughness.Set(0.3)
        viewport = object.__new__(OvrtxViewport)
        viewport._sync_engine = OvstageSyncEngine()
        viewport._sync_engine.capture_baseline(stage, 0)
        viewport.stage = object()
        viewport.stage_pool = {}
        viewport.temp_usd_path = "prepared.usdc"
        viewport._transform_overlay_layer = None
        viewport._last_fog_state = (None, "Y", False)
        viewport.overlay_path = None
        viewport._cache_stage_skel_bindings = Mock(return_value={})
        viewport._compute_skinned_points_map = Mock(return_value={})

        def replay(layer):
            path = str(directory / ("second.usda" if viewport.overlay_path else "first.usda"))
            self.assertTrue(layer.Export(path))
            viewport.overlay_path = path

        viewport._apply_material_delta = Mock(side_effect=replay)
        visibility.Set(UsdGeom.Tokens.inherited)
        self.assertTrue(viewport._try_unified_stage_diff_sync(
            stage, {}, {}, {}, "outline", "first", "static", "suffix", None, False,
        ))
        roughness.Set(0.5)
        self.assertTrue(viewport._try_unified_stage_diff_sync(
            stage, {}, {}, {}, "outline", "second", "static", "suffix", None, False,
        ))
        delta = Sdf.Layer.FindOrOpen(viewport.overlay_path)
        self.assertEqual(delta.GetAttributeAtPath("/Cube.visibility").default, UsdGeom.Tokens.inherited)
        self.assertEqual(delta.GetAttributeAtPath("/Shader.inputs:roughness").default, 0.5)
        self.assertEqual(viewport._apply_material_delta.call_count, 2)

    def test_closed_blender_mesh_uses_generated_normals_only_in_rtx_snapshot(self):
        from ovrtx_worker import _use_generated_normals_for_closed_blender_meshes
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        stage = Usd.Stage.CreateInMemory()
        for name in ("Closed", "Open", "Transparent", "OtherSource"):
            mesh = UsdGeom.Mesh.Define(stage, "/" + name)
            mesh.CreateDoubleSidedAttr(True)
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
            mesh.CreateNormalsAttr([(0, 0, 1)] * 4)
            mesh.SetNormalsInterpolation("vertex")
            faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
            if name == "Open":
                faces = faces[:9]
            mesh.CreateFaceVertexIndicesAttr(faces)
            mesh.CreateFaceVertexCountsAttr([3] * (len(faces) // 3))
            if name != "OtherSource":
                mesh.GetPrim().CreateAttribute("userProperties:blender:data_name", Sdf.ValueTypeNames.String).Set(name)
            if name == "Transparent":
                material = UsdShade.Material.Define(stage, "/Glass")
                shader = UsdShade.Shader.Define(stage, "/Glass/Surface")
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.5)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        preview = stage.Flatten()
        _use_generated_normals_for_closed_blender_meshes(preview)
        rendered = Usd.Stage.Open(preview)
        self.assertIsNone(UsdGeom.Mesh.Get(rendered, "/Closed").GetNormalsAttr().Get())
        self.assertTrue(UsdGeom.Mesh.Get(rendered, "/Closed").GetDoubleSidedAttr().Get())
        self.assertEqual(len(UsdGeom.Mesh.Get(stage, "/Closed").GetNormalsAttr().Get()), 4)
        for name in ("Open", "Transparent", "OtherSource"):
            self.assertEqual(len(UsdGeom.Mesh.Get(rendered, "/" + name).GetNormalsAttr().Get()), 4, name)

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

    @unittest.skipUnless(os.environ.get("ORCHFLOW_TEST_RTX_CAMERA") == "1", "Requires a working RTX renderer")
    def test_hdri_edits_after_accumulation_recovery(self):
        from copy import deepcopy
        from ovrtx_worker import OvrtxViewport
        from pxr import Sdf, Usd, UsdGeom, Vt

        directory = self.enterContext(tempfile.TemporaryDirectory())
        sample = Path(directory) / "animated.usda"
        source_stage = Usd.Stage.CreateNew(sample.as_posix())
        cube = UsdGeom.Cube.Define(source_stage, "/Cube")
        source_stage.SetDefaultPrim(cube.GetPrim())
        translate = cube.AddTranslateOp()
        translate.Set((0, 0, 0), 0)
        translate.Set((1, 0, 0), 1)
        # Animated point instancers still exercise the population reopen path.
        instances = UsdGeom.PointInstancer.Define(source_stage, "/Cube/Instances")
        prototype = UsdGeom.Cube.Define(source_stage, "/Cube/Instances/Prototype")
        instances.CreatePrototypesRel().SetTargets([prototype.GetPath()])
        instances.CreateProtoIndicesAttr([0])
        positions = instances.CreatePositionsAttr()
        positions.Set([(0, 0, 0)], 0)
        positions.Set([(0, 2, 0)], 1)
        source_stage.GetRootLayer().Save()
        hdri = {"id": "hdri", "operation": "hdri", "hdri": {"intensity": 1.0}}
        graph = {
            "targetNodeId": "hdri",
            "nodes": [{"id": "source", "operation": "source", "inputDependencyId": "asset", "instanced": False}, hdri],
            "edges": [{"id": "scene", "source": "source", "target": "hdri"}],
            "dependencies": [{"id": "asset", "path": sample.as_posix()}],
        }
        request = {
            "graph": graph, "width": 160, "height": 120, "ovrtxMode": "pathTracing",
            "maxSamples": 2, "materials": "scene",
        }
        viewport = OvrtxViewport()
        self.addCleanup(viewport.close)
        viewport.render(deepcopy(request))
        # A point overlay uses the same population reference lifecycle as
        # skeletal previews, without needing a rigged fixture.
        points = [("/Scene/Cube", Vt.Vec3fArray([(0, 0, 0)]))]
        viewport._swap_pose_overlay(points)
        hdri["hdri"]["intensity"] = 2.0
        self.assertEqual(viewport.render(deepcopy(request))["updateKind"], "light-delta-fast")
        viewport._swap_pose_overlay(points)
        self.assertTrue(viewport._recover_stalled_ovstage(request, "pathTracing", 2))
        viewport.render(deepcopy(request))
        request["frame"] = 1
        self.assertEqual(viewport.render(deepcopy(request))["updateKind"], "frame-reopen")
        recovered_stage = viewport.stage

        for intensity, kind in ((4.0, "light-delta-fast"), (0.5, "light-delta-fast"), (4.0, "cache-hit")):
            hdri["hdri"]["intensity"] = intensity
            self.assertEqual(viewport.render(deepcopy(request))["updateKind"], kind)
            self.assertIs(viewport.stage, recovered_stage)
            layer = Sdf.Layer.FindOrOpen(viewport.overlay_path)
            self.assertEqual(layer.GetAttributeAtPath("/Scene/OrchFlowHDRI.inputs:intensity").default, intensity)

    @unittest.skipUnless(os.environ.get("ORCHFLOW_TEST_RTX_CAMERA") == "1", "Requires a working RTX renderer")
    def test_upstream_edit_preserves_hdri_orientation(self):
        from copy import deepcopy
        from ovrtx_worker import OvrtxViewport
        from pxr import UsdGeom

        source = {"id": "source", "operation": "source", "inputDependencyId": "asset"}
        dome_path = "/Scene/OrchFlowHDRI"
        graph = {
            "targetNodeId": "hdri",
            "nodes": [source, {"id": "hdri", "operation": "hdri", "hdri": {"rotation": 37}}],
            "edges": [{"id": "scene", "source": "source", "target": "hdri"}],
            "dependencies": [{"id": "asset", "path": str(Path(__file__).resolve().parents[1] / "samples" / "layered.usda")}],
        }
        request = {
            "graph": graph, "width": 160, "height": 120, "upAxis": "Y",
            "ovrtxMode": "pathTracing", "maxSamples": 2, "materials": "scene",
        }
        viewport = OvrtxViewport()
        self.addCleanup(viewport.close)
        viewport.render(deepcopy(request))

        def orientation():
            dome = viewport.current_usd_stage.GetPrimAtPath(dome_path)
            return UsdGeom.Xformable(dome).GetLocalTransformation()

        initial = orientation()
        viewport._write_ovstage_xforms = Mock(wraps=viewport._write_ovstage_xforms)
        for scale in (1.5, 0.75):
            source["scale"] = scale
            self.assertEqual(viewport.render(deepcopy(request))["updateKind"], "stage-diff-sync")
            self.assertEqual(orientation(), initial)
        self.assertGreaterEqual(viewport._write_ovstage_xforms.call_count, 2)
        for write in viewport._write_ovstage_xforms.call_args_list:
            self.assertNotIn(dome_path, write.args[0])

    def test_light_preview_does_not_scale_inherited_values_again(self):
        from copy import deepcopy
        from ovrtx_worker import OvrtxViewport
        from pxr import Usd, UsdGeom, UsdLux
        from usd_graph import compile_graph

        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / "light.usda"
        source = Usd.Stage.CreateNew(path.as_posix())
        light = UsdLux.RectLight.Define(source, "/Key")
        source.SetDefaultPrim(light.GetPrim())
        light.CreateIntensityAttr(5.0)
        light.AddTranslateOp().Set((3, 0, 0))
        source.GetRootLayer().Save()

        light_node = {
            "id": "light", "operation": "light", "lightIntensityScale": 2.0, "scale": 2.0,
            "lightOverrides": [{"mode": "override", "lightPath": "/Scene/Key", "exposure": 0.0}],
        }
        graph = {
            "targetNodeId": "light",
            "nodes": [{"id": "source", "operation": "source", "inputDependencyId": "asset"}, light_node],
            "edges": [{"id": "scene", "source": "source", "target": "light"}],
            "dependencies": [{"id": "asset", "path": path.as_posix()}],
        }
        stage, alive, _ = compile_graph(graph)
        viewport = object.__new__(OvrtxViewport)
        viewport.base_layer = stage.Flatten()
        viewport.overlay_path = None
        for exposure in (1.0, -1.0):
            edited = deepcopy(graph)
            edited["nodes"][1]["lightOverrides"][0]["exposure"] = exposure
            self.assertIsNone(viewport._try_fast_light_delta(graph, edited))
            composed, alive, _ = compile_graph(edited)
            key_light = UsdLux.RectLight.Get(composed, "/Scene/Key")
            self.assertAlmostEqual(key_light.GetIntensityAttr().Get(), 10.0)
            self.assertAlmostEqual(key_light.GetExposureAttr().Get(), exposure)
            transform = UsdGeom.Xformable(key_light).GetLocalTransformation()
            self.assertAlmostEqual(transform.ExtractTranslation()[0], 6.0)
            graph = edited

    def test_live_delta_preserves_population_stage_metrics(self):
        from unittest.mock import patch
        from ovrtx_worker import OvrtxViewport
        from pxr import Sdf, Usd, UsdGeom

        directory = self.enterContext(tempfile.TemporaryDirectory())
        base_path = Path(directory) / "preview.usda"
        base = Usd.Stage.CreateNew(base_path.as_posix())
        base.SetDefaultPrim(UsdGeom.Xform.Define(base, "/Scene").GetPrim())
        UsdGeom.SetStageMetersPerUnit(base, 1.0)
        UsdGeom.SetStageUpAxis(base, UsdGeom.Tokens.z)
        base.SetTimeCodesPerSecond(48.0)
        base.GetRootLayer().Save()

        viewport = object.__new__(OvrtxViewport)
        viewport.base_layer = base.GetRootLayer()
        viewport.current_usd_stage = base
        viewport.temp_usd_path = base_path.as_posix()
        viewport.stage = Mock()
        viewport.ordinal = 0
        viewport._restore_population_overlays = Mock()
        viewport._write_viewport_resolution = Mock()
        with patch("ovrtx_worker.ovstage.population.open_usd_from_string") as populate:
            viewport._apply_material_delta_path(None)

        wrapper = Sdf.Layer.CreateAnonymous()
        self.assertTrue(wrapper.ImportFromString(populate.call_args.args[1]))
        replay = Usd.Stage.Open(wrapper)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(replay), 1.0)
        self.assertEqual(UsdGeom.GetStageUpAxis(replay), UsdGeom.Tokens.z)
        self.assertEqual(replay.GetTimeCodesPerSecond(), 48.0)
        self.assertEqual(replay.GetDefaultPrim().GetName(), "Scene")

    def test_snapshot_replay_does_not_restore_disabled_fog(self):
        from unittest.mock import patch
        from ovrtx_worker import OvrtxViewport, _VIEWPORT_PRODUCTS
        from pxr import Sdf, Usd, UsdRender
        import fog

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        base = Usd.Stage.CreateNew(str(folder / "base.usda"))
        for path in _VIEWPORT_PRODUCTS:
            prim = UsdRender.Product.Define(base, path).GetPrim()
            fog.apply_atmosphere(prim, {"enabled": True, "volumetricEnabled": True}, "Y", False)
        base.GetRootLayer().Save()

        viewport = object.__new__(OvrtxViewport)
        viewport.base_layer = base.GetRootLayer()
        viewport.current_usd_stage = base
        viewport.temp_usd_path = base.GetRootLayer().realPath
        viewport.stage = Mock()
        viewport.ordinal = 0
        viewport._last_fog_state = (None, "Y", False)
        viewport._restore_population_overlays = Mock()
        viewport._write_viewport_resolution = Mock()
        viewport.renderer = Mock()
        with (
            patch("ovrtx_worker.ovstage.population.open_usd_from_string") as populate,
            patch("ovrtx_worker.ovstage.Stage", return_value=Mock()),
        ):
            viewport._apply_material_delta_path(None)
            self.assertTrue(viewport._recover_stalled_ovstage({"frame": 4}, "pathTracing", 512))
        self.assertEqual(populate.call_count, 2)

        wrapper = Sdf.Layer.CreateAnonymous()
        self.assertTrue(wrapper.ImportFromString(populate.call_args.args[1]))
        replay = Usd.Stage.Open(wrapper)
        for path in _VIEWPORT_PRODUCTS:
            self.assertFalse(replay.GetPrimAtPath(path).GetAttribute("omni:rtx:pt:ptvol:enabled").Get())
            self.assertTrue(base.GetPrimAtPath(path).GetAttribute("omni:rtx:pt:ptvol:enabled").Get())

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
