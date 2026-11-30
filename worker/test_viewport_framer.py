import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("ovrtx"), "Requires the isolated RTX Python runtime")
class ViewportFramerTests(unittest.TestCase):
    def test_frame_all_matches_selecting_all_geometry_at_current_frame(self):
        from pxr import Gf, Usd, UsdGeom

        from ovrtx_worker import OvrtxViewport
        from viewport_framer import ViewportFramer

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Scene")
        translation = root.AddTranslateOp()
        translation.Set(Gf.Vec3d(0), 0)
        translation.Set(Gf.Vec3d(20, 0, 0), 12)
        UsdGeom.Cube.Define(stage, "/Scene/Cube")
        UsdGeom.Sphere.Define(stage, "/Scene/Sphere").AddTranslateOp().Set(Gf.Vec3d(6, 0, 0))
        UsdGeom.Cube.Define(stage, "/Render/Helper").AddTranslateOp().Set(Gf.Vec3d(100, 0, 0))

        viewport = object.__new__(OvrtxViewport)
        viewport.current_usd_stage = stage
        viewport._current_render_graph = None
        viewport.camera_fit_key = ("scene", 0)
        viewport.scene_camera_anchor = ViewportFramer.compute_camera_bounds(stage, None, Usd.TimeCode(0))

        request = {
            "cameraSession": "scene", "frameFit": 1, "frame": 12,
            "cameraAnchor": {"session": "scene", "fit": 1, "center": [3, 0, 0], "radius": 1},
        }
        all_params = viewport._compute_camera_params(request, 640, 360)
        self.assertEqual(viewport.camera_anchor[0], Gf.Vec3d(23, 0, 0))
        selected_params = viewport._compute_camera_params(
            {**request, "frameFit": 2, "frameTarget": "/Scene"}, 640, 360
        )
        self.assertEqual(all_params, selected_params)
