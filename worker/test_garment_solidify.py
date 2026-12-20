import unittest
from collections import Counter

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from garment_solidify import solidify_garment


class GarmentSolidifyTests(unittest.TestCase):
    def garment(self, animated=False):
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Scene")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        root.AddScaleOp().Set(Gf.Vec3f(2, 3, 4))
        mesh = UsdGeom.Mesh.Define(stage, "/Scene/Garment")
        mesh.CreateFaceVertexCountsAttr([3, 3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        if animated:
            mesh.GetPointsAttr().Set(points, 1)
            mesh.GetPointsAttr().Set([(x, y, 1) for x, y, _ in points], 2)
        else:
            mesh.GetPointsAttr().Set(points)
        uvs = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying,
        )
        uvs.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        uvs.SetIndices([0, 1, 2, 0, 2, 3])
        material = UsdShade.Material.Define(stage, "/Scene/Fabric")
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        subset = binding.CreateMaterialBindSubset("Trim", [0])
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
        return stage

    def test_closed_shell_keeps_uvs_and_materials_and_measures_scene_thickness(self):
        stage = self.garment()
        before = stage.GetRootLayer().ExportToString()
        result = solidify_garment(stage, {
            "thicknessMm": 4, "offset": -1, "edgeMode": "closed", "rimSegments": 2,
        })
        mesh = UsdGeom.Mesh.Get(result, "/Scene/Garment")
        points = np.asarray(mesh.GetPointsAttr().Get())
        self.assertEqual(len(points), 12)
        face_counts = list(mesh.GetFaceVertexCountsAttr().Get())
        self.assertEqual(face_counts, [3, 3, 3, 3] + [4] * 8)
        faces = np.split(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), np.cumsum(face_counts)[:-1])
        edges = Counter((a, b) for face in faces for a, b in zip(face, np.roll(face, -1)))
        self.assertTrue(all(count == edges[b, a] == 1 for (a, b), count in edges.items()))
        np.testing.assert_allclose(points[:4, 2], 0)
        np.testing.assert_allclose(points[4:8, 2] * 4, -0.004)
        np.testing.assert_allclose(points[8:, 2] * 4, -0.002)
        rim_shift = (points[8:, :2] - points[:4, :2]) * [2, 3]
        np.testing.assert_allclose(np.linalg.norm(rim_shift, axis=1), 0.001, rtol=2e-4)
        self.assertTrue((rim_shift[0] < 0).all())
        uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        self.assertEqual(list(uv.GetIndices())[:12], [0, 1, 2, 0, 2, 3, 2, 1, 0, 3, 2, 0])
        self.assertEqual(len(uv.ComputeFlattened()), 44)
        subset = UsdGeom.Subset.Get(result, "/Scene/Garment/Trim")
        self.assertEqual(len(subset.GetIndicesAttr().Get()), 6)
        material, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
        self.assertEqual(str(material.GetPath()), "/Scene/Fabric")
        normals = np.asarray(mesh.GetNormalsAttr().Get())
        self.assertEqual(len(normals), 44)
        np.testing.assert_allclose(normals[:6, 2], 1)
        np.testing.assert_allclose(normals[6:12, 2], -1)
        rim_normals = normals[12:].reshape(2, 4, 4, 3)
        np.testing.assert_allclose(rim_normals[0, :, :2, 2], 1)
        np.testing.assert_allclose(rim_normals[:, 0, 2:, 2], [[0, 0], [-1, -1]], atol=1e-6)
        np.testing.assert_allclose(rim_normals[1, :, :2, 2], 0, atol=1e-6)
        self.assertEqual(stage.GetRootLayer().ExportToString(), before)

    def test_extruded_uvs_follow_source_points_and_seam_corners_after_uv_edits(self):
        stage = self.garment()
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/Garment")
        api = UsdGeom.PrimvarsAPI(mesh)
        vertex = api.CreatePrimvar("vertexUV", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        vertex.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        seam = api.GetPrimvar("st")
        seam.Set([(0, 0), (1, 0), (1, 1), (0, 1), (0.2, 0.3)])
        settings = {"thicknessMm": 4, "offset": -1, "edgeMode": "closed", "rimSegments": 3}
        solidify_garment(stage, settings)
        # Same geometry, changed UV values and corner indices.
        vertex.Set([(0.1, 0), (1, 0), (1, 1), (0, 1)])
        seam.SetIndices([0, 1, 2, 4, 2, 3])
        for mode in ("closed", "open", "rimOnly"):
            with self.subTest(mode=mode):
                result = solidify_garment(stage, {**settings, "edgeMode": mode})
                output = UsdGeom.Mesh.Get(result, mesh.GetPath())
                out_api = UsdGeom.PrimvarsAPI(output)
                point_uvs = np.asarray(out_api.GetPrimvar("vertexUV").ComputeFlattened())
                points = np.asarray(output.GetPointsAttr().Get())
                self.assertEqual(len(point_uvs), len(points))
                expected = np.asarray(vertex.Get())
                for start in range(0, len(points), 4):
                    np.testing.assert_array_equal(point_uvs[start:start + 4], expected)
                corner_uvs = np.asarray(out_api.GetPrimvar("st").ComputeFlattened())
                original = np.asarray(seam.ComputeFlattened())
                np.testing.assert_array_equal(corner_uvs[:6], original)
                skin_count = 6 if mode == "rimOnly" else 12
                if mode != "rimOnly":
                    np.testing.assert_array_equal(corner_uvs[6:12], original[[2, 1, 0, 5, 4, 3]])
                self.assertEqual(len(corner_uvs), len(output.GetFaceVertexIndicesAttr().Get()))
                if mode != "open":
                    rim_ring = original[[1, 0, 0, 1, 3, 5, 5, 3,
                                         2, 1, 1, 2, 5, 4, 4, 5]]
                    np.testing.assert_array_equal(corner_uvs[skin_count:], np.tile(rim_ring, (3, 1)))

    def test_rounded_loop_depths_and_outward_direction_under_reflection(self):
        stage = self.garment()
        stage.GetDefaultPrim().GetAttribute("xformOp:scale").Set(Gf.Vec3f(-2, 3, 4))
        settings = {"thicknessMm": 4, "offset": 0, "edgeMode": "closed", "rimSegments": 4}
        rounded = solidify_garment(stage, settings)
        flat = solidify_garment(stage, {**settings, "rimSegments": 1})
        points = np.asarray(UsdGeom.Mesh.Get(rounded, "/Scene/Garment").GetPointsAttr().Get())
        flat_points = np.asarray(UsdGeom.Mesh.Get(flat, "/Scene/Garment").GetPointsAttr().Get())
        np.testing.assert_array_equal(points[:8], flat_points)
        self.assertTrue((points[8:, 0].reshape(3, 4)[:, 0] < 0).all())
        np.testing.assert_allclose(points[8:, 2].reshape(3, 4)[:, 0] * 4, [0.0014142, 0, -0.0014142], atol=1e-7)
        flat_normals = np.asarray(UsdGeom.Mesh.Get(flat, "/Scene/Garment").GetNormalsAttr().Get())
        np.testing.assert_allclose(flat_normals[12:, 2], 0)

    def test_edge_modes_and_animated_points(self):
        stage = self.garment(animated=True)
        for edge_mode, points, faces in (("open", 8, 4), ("rimOnly", 8, 6)):
            with self.subTest(edge_mode=edge_mode):
                result = solidify_garment(stage, {
                    "thicknessMm": 4, "offset": 1, "edgeMode": edge_mode, "rimSegments": 1,
                })
                mesh = UsdGeom.Mesh.Get(result, "/Scene/Garment")
                self.assertEqual(len(mesh.GetFaceVertexCountsAttr().Get()), faces)
                self.assertEqual(mesh.GetPointsAttr().GetTimeSamples(), [1, 2])
                first = np.asarray(mesh.GetPointsAttr().Get(1))
                second = np.asarray(mesh.GetPointsAttr().Get(2))
                self.assertEqual(len(first), points)
                np.testing.assert_allclose(first[:4, 2] * 4, 0.004)
                np.testing.assert_allclose(first[4:, 2], 0)
                np.testing.assert_allclose(second - first, np.tile([0, 0, 1], (points, 1)))

    def test_disabled_is_a_passthrough_and_varying_topology_is_rejected(self):
        stage = self.garment(animated=True)
        settings = {"thicknessMm": 0, "offset": -1, "edgeMode": "closed", "rimSegments": 1}
        self.assertIs(solidify_garment(stage, settings), stage)
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/Garment")
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 3, 2], 2)
        with self.assertRaisesRegex(ValueError, "fixed mesh topology"):
            solidify_garment(stage, {**settings, "thicknessMm": 4})
