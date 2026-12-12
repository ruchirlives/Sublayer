"""Tests for Unified Stage Diff Sync (`worker/ovstage_sync.py`)."""

import unittest

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

from ovstage_sync import OvstageSyncEngine


def _make_stage(mesh_a_y=0.0, mesh_b_active=True, mesh_b_x=2.0, light_intensity=1.0, add_cube=False):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(root.GetPrim())

    ma = UsdGeom.Mesh.Define(stage, "/Scene/MeshA")
    ma.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(0.0, mesh_a_y, 0.0),
            Gf.Vec3f(1.0, mesh_a_y, 0.0),
            Gf.Vec3f(1.0, mesh_a_y, 1.0),
            Gf.Vec3f(0.0, mesh_a_y, 1.0),
        ])
    )
    ma.CreateFaceVertexCountsAttr([4])
    ma.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

    mb = UsdGeom.Mesh.Define(stage, "/Scene/MeshB")
    mb.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(1.0, 0.0, 0.0),
            Gf.Vec3f(0.5, 1.0, 0.0),
        ])
    )
    mb.CreateFaceVertexCountsAttr([3])
    mb.CreateFaceVertexIndicesAttr([0, 1, 2])
    mb.AddTranslateOp().Set(Gf.Vec3d(mesh_b_x, 0.0, 0.0))
    if not mesh_b_active:
        mb.GetPrim().SetActive(False)

    light = UsdLux.DistantLight.Define(stage, "/Scene/KeyLight")
    light.CreateIntensityAttr(light_intensity)

    if add_cube:
        UsdGeom.Cube.Define(stage, "/Scene/NewCube")

    return stage


class TestOvstageSyncEngine(unittest.TestCase):
    def test_noop_diff_on_identical_stage(self):
        eng = OvstageSyncEngine()
        s1 = _make_stage()
        eng.capture_baseline(s1, 0.0)
        s2 = _make_stage()
        diff = eng.compute_diff(s2, 0.0)
        self.assertTrue(diff.is_noop)
        self.assertFalse(diff.requires_full_repopulate)
        self.assertEqual(diff.structural_paths, [])

    def test_points_xform_and_light_scalar_diffs_are_in_memory_only(self):
        eng = OvstageSyncEngine()
        s1 = _make_stage(mesh_a_y=0.0, mesh_b_x=2.0, light_intensity=1.0)
        eng.capture_baseline(s1, 0.0)

        s2 = _make_stage(mesh_a_y=0.75, mesh_b_x=5.0, light_intensity=4.5)
        diff = eng.compute_diff(s2, 0.0)
        self.assertFalse(diff.is_noop)
        self.assertFalse(diff.requires_full_repopulate)
        self.assertEqual(diff.structural_paths, [])
        self.assertEqual(diff.points_changed, ["/Scene/MeshA"])
        self.assertEqual([p for p, _, _ in diff.xform_changed], ["/Scene/MeshB"])
        self.assertEqual(len(diff.light_scalar_changed), 1)
        self.assertEqual(diff.light_scalar_changed[0][0], "/Scene/KeyLight")
        self.assertAlmostEqual(diff.light_scalar_changed[0][1]["inputs:intensity"], 4.5, places=5)

    def test_delete_hides_and_undelete_reactivates_without_structural_rebuild(self):
        eng = OvstageSyncEngine()
        s1 = _make_stage(mesh_b_active=True)
        eng.capture_baseline(s1, 0.0)

        # Deactivate MeshB -> kept resident & hidden
        s_del = _make_stage(mesh_b_active=False)
        d1 = eng.compute_diff(s_del, 0.0)
        self.assertEqual(d1.structural_paths, [])
        self.assertEqual(d1.hide_paths, ["/Scene/MeshB"])
        self.assertEqual(d1.show_paths, [])
        eng.commit_diff(d1)

        # Reactivate MeshB -> shown instantly, zero structural rebuild
        s_back = _make_stage(mesh_b_active=True)
        d2 = eng.compute_diff(s_back, 0.0)
        self.assertEqual(d2.structural_paths, [])
        self.assertEqual(d2.hide_paths, [])
        self.assertEqual(d2.show_paths, ["/Scene/MeshB"])

    def test_brand_new_prim_flags_only_that_structural_path(self):
        eng = OvstageSyncEngine()
        s1 = _make_stage(add_cube=False)
        eng.capture_baseline(s1, 0.0)

        s2 = _make_stage(add_cube=True)
        diff = eng.compute_diff(s2, 0.0)
        self.assertFalse(diff.requires_full_repopulate)
        self.assertEqual(diff.structural_paths, ["/Scene/NewCube"])

    def test_camera_skel_animation_and_skelroot_promotion_are_noop(self):
        from pxr import UsdSkel

        eng = OvstageSyncEngine()
        s1 = _make_stage()
        UsdGeom.Xform.Define(s1, "/Scene/Rig")
        eng.capture_baseline(s1, 0.0)

        # Adding a Camera, promoting Rig Xform -> SkelRoot, and adding SkelAnimation must be a no-op
        s2 = _make_stage()
        UsdSkel.Root.Define(s2, "/Scene/Rig")
        UsdSkel.Skeleton.Define(s2, "/Scene/Rig/Skel")
        UsdSkel.Animation.Define(s2, "/Scene/Rig/Skel/_OrchFlowPose_123")
        UsdGeom.Camera.Define(s2, "/Scene/ShotCam")

        diff = eng.compute_diff(s2, 0.0)
        self.assertTrue(diff.is_noop)
        self.assertEqual(diff.structural_paths, [])

    def test_material_addition_and_binding_change_are_incremental(self):
        from pxr import UsdShade

        eng = OvstageSyncEngine()
        s1 = _make_stage()
        eng.capture_baseline(s1, 0.0)

        s2 = _make_stage()
        mat = UsdShade.Material.Define(s2, "/Scene/NewMat")
        shd = UsdShade.Shader.Define(s2, "/Scene/NewMat/Surface")
        shd.CreateIdAttr("UsdPreviewSurface")
        shd.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
        mat.CreateSurfaceOutput().ConnectToSource(shd.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(s2.GetPrimAtPath("/Scene/MeshA")).Bind(mat)

        diff = eng.compute_diff(s2, 0.0)
        self.assertFalse(diff.requires_full_repopulate)
        self.assertEqual(diff.structural_paths, [])
        self.assertEqual(sorted(diff.material_paths), ["/Scene/NewMat", "/Scene/NewMat/Surface"])
        self.assertEqual(diff.binding_changed, [("/Scene/MeshA", "/Scene/NewMat")])


if __name__ == "__main__":
    unittest.main()
