import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from garment_solidify import solidify_garment
from md_garment_cache import apply_garment_shading, replace_garment, wrap_garment


class MdGarmentWrapTests(unittest.TestCase):
    def _build_retopo_target_and_triangle_cache(
        self,
        *,
        overlapping_uvs=False,
        include_target_uvs=True,
        thickness_offset=0.0,
    ):
        # Upstream stage: MD-retopologized quad mesh (0.1m x 0.1m, 2x2 quads = 9 vertices) in metres.
        upstream = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(upstream, "/Scene")
        upstream.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(upstream, 1.0)
        upstream.SetStartTimeCode(0)
        upstream.SetEndTimeCode(10)

        target = UsdGeom.Mesh.Define(upstream, "/Scene/RetopoDress")
        # 2x2 quad grid on [0, 0.1] x [0, 0.1] at z = thickness_offset.
        t_pts = []
        t_uvs = []
        for iy in range(3):
            for ix in range(3):
                t_pts.append((ix * 0.05, iy * 0.05, thickness_offset))
                t_uvs.append((ix * 0.5, iy * 0.5))
        t_counts = [4, 4, 4, 4]
        t_indices = [
            0, 1, 4, 3,
            1, 2, 5, 4,
            3, 4, 7, 6,
            4, 5, 8, 7,
        ]
        if overlapping_uvs:
            # Second quad panel at z = 0.2m sharing identical [0, 1] UVs.
            base = len(t_pts)
            for iy in range(3):
                for ix in range(3):
                    t_pts.append((ix * 0.05, iy * 0.05, 0.2 + thickness_offset))
                    t_uvs.append((ix * 0.5, iy * 0.5))
            t_counts.extend([4, 4, 4, 4])
            t_indices.extend([i + base for i in [0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7]])

        target.CreateFaceVertexCountsAttr(t_counts)
        target.CreateFaceVertexIndicesAttr(t_indices)
        target.GetPointsAttr().Set(t_pts)
        if include_target_uvs:
            uv_pv = UsdGeom.PrimvarsAPI(target).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex,
            )
            uv_pv.Set(t_uvs)
        material = UsdShade.Material.Define(upstream, "/Scene/Silk")
        UsdShade.MaterialBindingAPI.Apply(target.GetPrim()).Bind(material)

        # Source Alembic stage: coarse animated triangle mesh in MD millimetres (100mm x 100mm).
        cache = Usd.Stage.CreateInMemory()
        cache.SetStartTimeCode(1)
        cache.SetEndTimeCode(3)
        src = UsdGeom.Mesh.Define(cache, "/GarmentSim")
        s_pts_1 = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0), (0.0, 100.0, 0.0)]
        # Frame 2: translate +50mm in Z.
        s_pts_2 = [(x, y, z + 50.0) for x, y, z in s_pts_1]
        # Frame 3: rotate 90 deg around X axis (y -> z, z -> -y) + translate +50mm in Z.
        s_pts_3 = [(x, -z, y + 50.0) for x, y, z in s_pts_1]
        s_counts = [3, 3]
        s_indices = [0, 1, 2, 0, 2, 3]
        s_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

        if overlapping_uvs:
            # Second triangle panel at z = 200mm (0.2m) that moves -30mm in Z on frame 2.
            b = 4
            s_pts_1.extend([(0.0, 0.0, 200.0), (100.0, 0.0, 200.0), (100.0, 100.0, 200.0), (0.0, 100.0, 200.0)])
            s_pts_2.extend([(x, y, z - 30.0) for x, y, z in s_pts_1[b:]])
            s_pts_3.extend([(x, y, z - 60.0) for x, y, z in s_pts_1[b:]])
            s_counts.extend([3, 3])
            s_indices.extend([b, b + 1, b + 2, b, b + 2, b + 3])
            s_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        src.CreateFaceVertexCountsAttr(s_counts)
        src.CreateFaceVertexIndicesAttr(s_indices)
        src.GetPointsAttr().Set(s_pts_1, 1)
        src.GetPointsAttr().Set(s_pts_2, 2)
        src.GetPointsAttr().Set(s_pts_3, 3)
        src_uv = UsdGeom.PrimvarsAPI(src).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex,
        )
        src_uv.Set(s_uvs)
        return upstream, cache

    def test_wrap_preserves_quad_topology_materials_and_transfers_animation(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache()
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, wrapped = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 10, "transferMode": "wrap", "subdivide": True},
                0.001,
            )
        self.assertEqual([str(p) for p in wrapped], ["/Scene/RetopoDress"])
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/RetopoDress")
        # Quad topology, UVs, and material binding are untouched.
        self.assertEqual(list(mesh.GetFaceVertexCountsAttr().Get()), [4, 4, 4, 4])
        self.assertEqual(mesh.GetSubdivisionSchemeAttr().Get(), UsdGeom.Tokens.catmullClark)
        self.assertEqual(mesh.GetInterpolateBoundaryAttr().Get(), UsdGeom.Tokens.edgeAndCorner)
        mat, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
        self.assertEqual(str(mat.GetPath()), "/Scene/Silk")

        # Frame 10 == Alembic frame 1 (rest), Frame 11 == +0.05m Z, Frame 12 == rotated 90 deg around X + 0.05m Z.
        pts_10 = np.asarray(mesh.GetPointsAttr().Get(10))
        pts_11 = np.asarray(mesh.GetPointsAttr().Get(11))
        pts_12 = np.asarray(mesh.GetPointsAttr().Get(12))
        np.testing.assert_allclose(pts_10[:, 2], 0.0, atol=1e-5)
        np.testing.assert_allclose(pts_11[:, 2], 0.05, atol=1e-5)
        # On frame 12, original y in [0, 0.1] rotated onto z + 0.05 -> [0.05, 0.15].
        np.testing.assert_allclose(pts_12[:, 2], pts_10[:, 1] + 0.05, atol=1e-5)
        np.testing.assert_allclose(pts_12[:, 1], 0.0, atol=1e-5)

    def test_wrap_disambiguates_overlapping_uv_islands_by_3d_rest_position(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache(overlapping_uvs=True)
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, _ = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap"},
                0.001,
            )
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/RetopoDress")
        pts_f2 = np.asarray(mesh.GetPointsAttr().Get(2))
        # Front panel (first 9 verts) moved +0.05m in Z; back panel (last 9 verts) moved -0.03m from 0.2m -> 0.17m.
        np.testing.assert_allclose(pts_f2[:9, 2], 0.05, atol=1e-5)
        np.testing.assert_allclose(pts_f2[9:, 2], 0.17, atol=1e-5)

    def test_wrap_3d_fallback_without_uvs_preserves_rotated_thickness_offset(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache(
            include_target_uvs=False, thickness_offset=0.01,
        )
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, _ = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap"},
                0.001,
            )
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/RetopoDress")
        # Rest frame matches +0.01m Z offset identically.
        pts_f1 = np.asarray(mesh.GetPointsAttr().Get(1))
        np.testing.assert_allclose(pts_f1[:, 2], 0.01, atol=1e-5)
        # Frame 3 rotates normal +Z to -Y, so the +0.01m normal offset rotates to y = -0.01m.
        pts_f3 = np.asarray(mesh.GetPointsAttr().Get(3))
        np.testing.assert_allclose(pts_f3[:, 1], -0.01, atol=1e-5)

    def test_wrap_composes_cleanly_with_solidify(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache()
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, wrapped = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap"},
                0.001,
            )
        solid = solidify_garment(
            stage,
            {"thicknessMm": 4, "offset": -1, "edgeMode": "closed", "rimSegments": 1},
            root_path=wrapped[0],
        )
        mesh = UsdGeom.Mesh.Get(solid, "/Scene/RetopoDress")
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        self.assertEqual(len(counts), 16)
        self.assertTrue(all(c == 4 for c in counts))
        self.assertIn(1.0, mesh.GetPointsAttr().GetTimeSamples())
        self.assertIn(3.0, mesh.GetPointsAttr().GetTimeSamples())

    def test_wrap_handles_completely_different_repacked_target_uvs(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache()
        # Repack target UVs into a rotated/flipped layout that does NOT match the Alembic's UVs.
        target = UsdGeom.Mesh.Get(upstream, "/Scene/RetopoDress")
        uv_pv = UsdGeom.PrimvarsAPI(target).GetPrimvar("st")
        repacked = [(1.0 - v, u) for u, v in uv_pv.Get()]
        uv_pv.Set(repacked)
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, _ = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap"},
                0.001,
            )
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/RetopoDress")
        # Target keeps its own repacked UVs verbatim, and animation still transfers accurately via 3D fallback.
        np.testing.assert_allclose(np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").Get()), repacked, atol=1e-6)
        pts_1 = np.asarray(mesh.GetPointsAttr().Get(1))
        pts_3 = np.asarray(mesh.GetPointsAttr().Get(3))
        np.testing.assert_allclose(pts_3[:, 2], pts_1[:, 1] + 0.05, atol=1e-5)
        np.testing.assert_allclose(pts_3[:, 1], 0.0, atol=1e-5)

    def test_replace_garment_supports_catmull_clark_and_smooth_normals(self):
        # Build a bent 2-triangle Alembic mesh with faceted faceVarying normals.
        upstream, _ = self._build_retopo_target_and_triangle_cache()
        cache = Usd.Stage.CreateInMemory()
        cache.SetStartTimeCode(1)
        cache.SetEndTimeCode(2)
        src = UsdGeom.Mesh.Define(cache, "/GarmentSim")
        src.CreateFaceVertexCountsAttr([3, 3])
        src.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        # Bent along the diagonal (0,2): two faces meet at 90 degrees so smooth vertex normals differ from faceted.
        src.GetPointsAttr().Set([(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0), (0.0, 100.0, 100.0)], 1)
        src.GetPointsAttr().Set([(0.0, 0.0, 10.0), (100.0, 0.0, 10.0), (100.0, 100.0, 10.0), (0.0, 100.0, 110.0)], 2)
        src.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        src.GetNormalsAttr().Set([(0, 0, 1)] * 3 + [(0, -1, 0)] * 3, 1)

        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            smooth_stage, _, mount = replace_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 10, "smoothNormals": True},
                0.001,
                "md-node",
            )
            subdiv_stage, _, mount_subdiv = replace_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 10, "subdivide": True},
                0.001,
                "md-node",
            )

        smooth_mesh = UsdGeom.Mesh.Get(smooth_stage, mount.AppendChild("GarmentSim"))
        self.assertEqual(smooth_mesh.GetSubdivisionSchemeAttr().Get(), UsdGeom.Tokens.none)
        self.assertEqual(smooth_mesh.GetNormalsInterpolation(), UsdGeom.Tokens.faceVarying)
        self.assertEqual(smooth_mesh.GetNormalsAttr().GetTimeSamples(), [10.0, 11.0])
        normals_f10 = np.asarray(smooth_mesh.GetNormalsAttr().Get(10))
        self.assertEqual(normals_f10.shape, (6, 3))
        # Shared seam corners (face 0 corner 0 and face 1 corner 0) must be averaged smoothly, not pure (0, 0, 1).
        self.assertTrue(normals_f10[0, 2] > 0.5 and normals_f10[0, 2] < 0.99)
        np.testing.assert_allclose(normals_f10[0], normals_f10[3], atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(normals_f10, axis=1), 1.0, atol=1e-5)

        subdiv_mesh = UsdGeom.Mesh.Get(subdiv_stage, mount_subdiv.AppendChild("GarmentSim"))
        self.assertEqual(subdiv_mesh.GetSubdivisionSchemeAttr().Get(), UsdGeom.Tokens.catmullClark)
        self.assertEqual(subdiv_mesh.GetInterpolateBoundaryAttr().Get(), UsdGeom.Tokens.edgeAndCorner)
        self.assertIsNone(subdiv_mesh.GetNormalsAttr().Get(10))

    def test_wrap_garment_supports_smooth_normals(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache()
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, _ = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap", "smoothNormals": True},
                0.001,
            )
        mesh = UsdGeom.Mesh.Get(stage, "/Scene/RetopoDress")
        self.assertEqual(mesh.GetNormalsInterpolation(), UsdGeom.Tokens.faceVarying)
        normals_f1 = np.asarray(mesh.GetNormalsAttr().Get(1))
        self.assertEqual(normals_f1.shape, (16, 3))
        np.testing.assert_allclose(normals_f1[:, 2], 1.0, atol=1e-5)

    def test_smooth_normals_welds_unwelded_md_quad_strips(self):
        # Two adjacent quads bent at 45 degrees with UNWELDED duplicate vertices along the shared edge.
        upstream, _ = self._build_retopo_target_and_triangle_cache()
        cache = Usd.Stage.CreateInMemory()
        cache.SetStartTimeCode(1)
        cache.SetEndTimeCode(1)
        src = UsdGeom.Mesh.Define(cache, "/GarmentSim")
        src.CreateFaceVertexCountsAttr([4, 4])
        src.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7])
        # Quad 1 on XY plane, Quad 2 shares edge (1,2) == (4,7) tilted 45 deg up (+X, +Z).
        src.GetPointsAttr().Set([
            (0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0), (0.0, 100.0, 0.0),
            (100.0, 0.0, 0.0), (170.71, 0.0, 70.71), (170.71, 100.0, 70.71), (100.0, 100.0, 0.0),
        ], 1)
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, mount = replace_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "smoothNormals": True},
                0.001,
                "md-node",
            )
        mesh = UsdGeom.Mesh.Get(stage, mount.AppendChild("GarmentSim"))
        normals = np.asarray(mesh.GetNormalsAttr().Get(1))
        # Unwelded duplicate seam corners 1 & 4 (and 2 & 7) must receive identical averaged smooth normals.
        np.testing.assert_allclose(normals[1], normals[4], atol=1e-5)
        np.testing.assert_allclose(normals[2], normals[7], atol=1e-5)
        self.assertTrue(0.8 < normals[1, 2] < 0.99)

    def test_smooth_normals_does_not_cancel_at_flipped_winding_seam(self):
        # Two adjacent quads sharing an edge with OPPOSITE winding (+Z and -Z).
        upstream, _ = self._build_retopo_target_and_triangle_cache()
        cache = Usd.Stage.CreateInMemory()
        cache.SetStartTimeCode(1)
        cache.SetEndTimeCode(1)
        src = UsdGeom.Mesh.Define(cache, "/GarmentSim")
        src.CreateFaceVertexCountsAttr([4, 4])
        # Face 0: (0,1,2,3) -> +Z; Face 1: (1,2,5,4) -> -Z (flipped winding across shared edge 1-2!).
        src.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 1, 2, 5, 4])
        src.GetPointsAttr().Set([
            (0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0), (0.0, 100.0, 0.0),
            (200.0, 0.0, 0.0), (200.0, 100.0, 0.0),
        ], 1)
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, mount = replace_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "smoothNormals": True},
                0.001,
                "md-node",
            )
        mesh = UsdGeom.Mesh.Get(stage, mount.AppendChild("GarmentSim"))
        normals = np.asarray(mesh.GetNormalsAttr().Get(1))
        # Face 0 corners keep unit +Z, Face 1 corners keep unit -Z — zero cancellation!
        np.testing.assert_allclose(normals[:4, 2], 1.0, atol=1e-5)
        np.testing.assert_allclose(normals[4:, 2], -1.0, atol=1e-5)

    def test_apply_garment_shading_after_solidify_preserves_smooth_and_catmull(self):
        upstream, cache = self._build_retopo_target_and_triangle_cache()
        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, wrapped = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap", "smoothNormals": True},
                0.001,
                apply_shading=False,
            )
        solid = solidify_garment(
            stage,
            {"thicknessMm": 4, "offset": -1, "edgeMode": "closed", "rimSegments": 1},
            root_path=wrapped[0],
        )
        smoothed = apply_garment_shading(solid, {"smoothNormals": True}, root_paths=wrapped)
        mesh = UsdGeom.Mesh.Get(smoothed, "/Scene/RetopoDress")
        self.assertEqual(mesh.GetNormalsInterpolation(), UsdGeom.Tokens.faceVarying)
        normals = np.asarray(mesh.GetNormalsAttr().Get(1))
        # 16 solidified quads -> 64 corners, all unit length, flat 90-deg rims stay crisp.
        self.assertEqual(normals.shape, (64, 3))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)

        subdiv = apply_garment_shading(solid, {"subdivide": True}, root_paths=wrapped)
        subdiv_mesh = UsdGeom.Mesh.Get(subdiv, "/Scene/RetopoDress")
        self.assertEqual(subdiv_mesh.GetSubdivisionSchemeAttr().Get(), UsdGeom.Tokens.catmullClark)
        self.assertIsNone(subdiv_mesh.GetNormalsAttr().Get(1))

    def test_replace_and_wrap_resolve_targets_after_upstream_branch_removed(self):
        _, cache = self._build_retopo_target_and_triangle_cache()
        upstream = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(upstream, "/Scene")
        upstream.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(upstream, 1.0)
        upstream.SetStartTimeCode(0)
        upstream.SetEndTimeCode(10)

        live_mesh_path = "/Scene/Branch_5e9692db8c2028dd/Scene/MD_Alembic/cloth_parent"
        live_mat_path = "/Scene/Branch_5e9692db8c2028dd/Scene/Looks/DressMat"
        target = UsdGeom.Mesh.Define(upstream, live_mesh_path)
        t_pts = [(ix * 0.05, iy * 0.05, 0.0) for iy in range(3) for ix in range(3)]
        t_uvs = [(ix * 0.5, iy * 0.5) for iy in range(3) for ix in range(3)]
        target.CreateFaceVertexCountsAttr([4, 4, 4, 4])
        target.CreateFaceVertexIndicesAttr([0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7])
        target.GetPointsAttr().Set(t_pts)
        UsdGeom.PrimvarsAPI(target).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex,
        ).Set(t_uvs)
        mat = UsdShade.Material.Define(upstream, live_mat_path)
        UsdShade.MaterialBindingAPI.Apply(target.GetPrim()).Bind(mat)

        stale_mesh_path = "/Scene/Branch_7ab3e7307b21d8ea/Branch_5e9692db8c2028dd/Scene/MD_Alembic/cloth_parent"
        stale_mat_path = "/Scene/Branch_7ab3e7307b21d8ea/Branch_5e9692db8c2028dd/Scene/Looks/DressMat"

        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            stage, _, mount = replace_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": [stale_mesh_path], "materialPath": stale_mat_path, "startFrame": 1},
                0.001,
                "md-node",
            )
            self.assertFalse(stage.GetPrimAtPath(live_mesh_path).IsActive())
            replaced_mesh = stage.GetPrimAtPath(mount.AppendChild("GarmentSim"))
            self.assertTrue(replaced_mesh.IsA(UsdGeom.Mesh))
            bound, _ = UsdShade.MaterialBindingAPI(replaced_mesh).ComputeBoundMaterial()
            self.assertEqual(str(bound.GetPath()), live_mat_path)

            wrap_stage, _, wrapped = wrap_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": [stale_mesh_path], "startFrame": 1, "transferMode": "wrap"},
                0.001,
            )
            self.assertEqual([str(p) for p in wrapped], [live_mesh_path])
            self.assertTrue(wrap_stage.GetPrimAtPath(live_mesh_path).IsActive())

    def test_replace_garment_disambiguates_inner_branch_and_fails_closed_on_tie(self):
        _, cache = self._build_retopo_target_and_triangle_cache()
        upstream = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(upstream, "/Scene")
        upstream.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(upstream, 1.0)

        for branch in ("Branch_5e9692db8c2028dd", "Branch_1111111111111111"):
            m = UsdGeom.Mesh.Define(upstream, f"/Scene/{branch}/Scene/cloth_parent")
            m.CreateFaceVertexCountsAttr([3])
            m.CreateFaceVertexIndicesAttr([0, 1, 2])
            m.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])

        with mock.patch("usd_graph._open_alembic_source_stage", return_value=cache):
            # Inner branch suffix uniquely identifies Branch_5e9692db8c2028dd.
            stage, _, _ = replace_garment(
                upstream,
                "garment_sim.abc",
                {"targetMeshPaths": ["/Scene/Branch_7ab3e7307b21d8ea/Branch_5e9692db8c2028dd/Scene/cloth_parent"], "startFrame": 1},
                0.001,
                "md-node",
            )
            self.assertFalse(stage.GetPrimAtPath("/Scene/Branch_5e9692db8c2028dd/Scene/cloth_parent").IsActive())
            self.assertTrue(stage.GetPrimAtPath("/Scene/Branch_1111111111111111/Scene/cloth_parent").IsActive())

            # Unbranched target matches both branches equally -> must fail closed.
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                replace_garment(
                    upstream,
                    "garment_sim.abc",
                    {"targetMeshPaths": ["/Scene/Scene/cloth_parent"], "startFrame": 1},
                    0.001,
                    "md-node",
                )

    def test_md_node_disk_cache_reused_across_worker_restarts_and_upstream_character(self):
        import os
        import md_garment_cache
        import usd_graph

        upstream, cache = self._build_retopo_target_and_triangle_cache()
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "shared_cache"
            src_usd = Path(tmp) / "character.usda"
            abc_file = Path(tmp) / "garment_sim.abc"
            upstream.GetRootLayer().Export(str(src_usd))
            abc_file.write_bytes(b"fake-alembic")

            def make_graph(start_frame=1, tx=0.0):
                return {
                    "targetNodeId": "xf",
                    "nodes": [
                        {"id": "src", "operation": "source", "inputDependencyId": "dep-src"},
                        {"id": "char", "operation": "character", "character": {}},
                        {
                            "id": "md",
                            "operation": "marvelous_designer",
                            "applicationMetersPerUnit": 0.001,
                            "mdGarmentCacheDependencyId": "dep-abc",
                            "mdGarmentCache": {
                                "targetMeshPaths": ["/Scene/Scene/RetopoDress"],
                                "startFrame": start_frame,
                            },
                        },
                        {
                            "id": "xf",
                            "operation": "transform",
                            "transform": {"translation": [tx, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]},
                        },
                    ],
                    "edges": [
                        {"id": "e1", "source": "src", "target": "char"},
                        {"id": "e2", "source": "char", "target": "md"},
                        {"id": "e3", "source": "md", "target": "xf"},
                    ],
                    "dependencies": [
                        {"id": "dep-src", "kind": "usd", "path": str(src_usd)},
                        {"id": "dep-abc", "kind": "asset", "path": str(abc_file)},
                    ],
                }

            real_replace = md_garment_cache.replace_garment
            with mock.patch.dict(os.environ, {"ORCHFLOW_SHARED_CACHE_DIR": str(cache_root)}), \
                 mock.patch("usd_graph._open_alembic_source_stage", return_value=cache), \
                 mock.patch("md_garment_cache.replace_garment", wraps=real_replace) as spy_replace:
                usd_graph.clear_graph_caches()

                # First compile (with live_transforms active, like ovrtx_worker): evaluates MD once and writes disk cache.
                stage1, _, _ = usd_graph.compile_graph(
                    make_graph(start_frame=1, tx=0.0),
                    live_transforms={},
                    _disk_cache_threshold=0.0,
                )
                self.assertEqual(spy_replace.call_count, 1)
                self.assertTrue(stage1.GetPrimAtPath("/Scene/MD_Alembic/GarmentSim").IsA(UsdGeom.Mesh))
                node_cache_files = list((cache_root / "nodes").glob("node_*.usdc"))
                self.assertEqual(len(node_cache_files), 2)

                # Simulate fresh worker / reopened file + downstream transform change: must load MD from disk cache!
                usd_graph.clear_graph_caches()
                stage2, _, _ = usd_graph.compile_graph(
                    make_graph(start_frame=1, tx=2.5),
                    live_transforms={},
                    _disk_cache_threshold=0.0,
                )
                self.assertEqual(spy_replace.call_count, 1)
                self.assertTrue(stage2.GetPrimAtPath("/Scene/MD_Alembic/GarmentSim").IsA(UsdGeom.Mesh))

                # Changing MD cache settings invalidates the key and recalculates.
                usd_graph.clear_graph_caches()
                usd_graph.compile_graph(
                    make_graph(start_frame=5, tx=2.5),
                    live_transforms={},
                    _disk_cache_threshold=0.0,
                )
                self.assertEqual(spy_replace.call_count, 2)

                # Explicit reload bypasses disk cache and recalculates.
                usd_graph.clear_graph_caches()
                usd_graph.compile_graph(
                    make_graph(start_frame=5, tx=2.5),
                    reload=True,
                    live_transforms={},
                    _disk_cache_threshold=0.0,
                )
                self.assertEqual(spy_replace.call_count, 3)

    def test_wrap_garment_prim_item_cache_survives_unrelated_upstream_edits_and_disk_reload(self):
        import md_garment_cache
        import prim_item_cache as pic

        with tempfile.TemporaryDirectory() as tmp:
            abc_file = Path(tmp) / "real_sim.abc"
            abc_file.write_bytes(b"mock-alembic-payload")
            upstream, cache = self._build_retopo_target_and_triangle_cache()
            prop = UsdGeom.Cube.Define(upstream, "/Scene/UnrelatedProp")
            prop_xform = prop.AddTranslateOp()
            prop_xform.Set(Gf.Vec3d(0.0, 0.0, 0.0))

            settings = {"targetMeshPaths": ["/Scene/RetopoDress"], "startFrame": 1, "transferMode": "wrap"}
            orig_bind = md_garment_cache._bind_target_to_source

            with mock.patch.object(pic, "_shared_items_root", return_value=tmp), \
                 mock.patch("usd_graph._open_alembic_source_stage", return_value=cache), \
                 mock.patch.object(md_garment_cache, "_bind_target_to_source", wraps=orig_bind) as spy_bind:
                pic.clear_item_cache()
                # Force disk persistence even though this tiny test runs in <0.25s
                orig_put = pic.put_cached_layer
                with mock.patch.object(pic, "put_cached_layer", side_effect=lambda *a, **kw: orig_put(*a, **{**kw, "disk_threshold": 0.0})):
                    stage1, _, _ = wrap_garment(upstream, str(abc_file), settings, 0.001)
                self.assertEqual(spy_bind.call_count, 1)

                # Unrelated upstream edit (moving a sibling prop) must hit in-memory item cache!
                prop_xform.Set(Gf.Vec3d(5.0, 2.0, -3.0))
                stage2, _, _ = wrap_garment(upstream, str(abc_file), settings, 0.001)
                self.assertEqual(spy_bind.call_count, 1)
                pts1 = np.asarray(UsdGeom.Mesh.Get(stage1, "/Scene/RetopoDress").GetPointsAttr().Get(2))
                pts2 = np.asarray(UsdGeom.Mesh.Get(stage2, "/Scene/RetopoDress").GetPointsAttr().Get(2))
                np.testing.assert_allclose(pts2, pts1, atol=1e-6)

                # Clearing in-memory cache must reload from shared disk item cache (zero re-wrap)!
                pic.clear_item_cache()
                stage3, _, _ = wrap_garment(upstream, str(abc_file), settings, 0.001)
                self.assertEqual(spy_bind.call_count, 1)
                pts3 = np.asarray(UsdGeom.Mesh.Get(stage3, "/Scene/RetopoDress").GetPointsAttr().Get(2))
                np.testing.assert_allclose(pts3, pts1, atol=1e-6)

                # Genuine edit to the garment mesh itself must invalidate and recalculate!
                dress = UsdGeom.Mesh.Get(upstream, "/Scene/RetopoDress")
                old_pts = list(dress.GetPointsAttr().Get())
                old_pts[0] = Gf.Vec3f(old_pts[0][0] + 0.01, old_pts[0][1], old_pts[0][2])
                dress.GetPointsAttr().Set(old_pts)
                wrap_garment(upstream, str(abc_file), settings, 0.001)
                self.assertEqual(spy_bind.call_count, 2)

    def test_solidify_garment_prim_item_cache_survives_unrelated_sibling_edits(self):
        import garment_solidify
        import prim_item_cache as pic

        with tempfile.TemporaryDirectory() as tmp:
            upstream, _ = self._build_retopo_target_and_triangle_cache()
            prop = UsdGeom.Cube.Define(upstream, "/Scene/UnrelatedProp")
            prop_xform = prop.AddTranslateOp()
            prop_xform.Set(Gf.Vec3d(0.0, 0.0, 0.0))

            cfg = {"thicknessMm": 4, "offset": -1, "edgeMode": "closed", "rimSegments": 1}
            orig_mesh = garment_solidify._solidify_mesh
            with mock.patch.object(pic, "_shared_items_root", return_value=tmp), \
                 mock.patch.object(garment_solidify, "_solidify_mesh", wraps=orig_mesh) as spy_solid:
                pic.clear_item_cache()
                s1 = solidify_garment(upstream, cfg, root_path="/Scene/RetopoDress")
                self.assertEqual(spy_solid.call_count, 1)

                # Moving an unrelated sibling must hit prim_item_cache!
                prop_xform.Set(Gf.Vec3d(3.0, 1.0, 0.0))
                s2 = solidify_garment(upstream, cfg, root_path="/Scene/RetopoDress")
                self.assertEqual(spy_solid.call_count, 1)
                np.testing.assert_allclose(
                    np.asarray(UsdGeom.Mesh.Get(s2, "/Scene/RetopoDress").GetPointsAttr().Get()),
                    np.asarray(UsdGeom.Mesh.Get(s1, "/Scene/RetopoDress").GetPointsAttr().Get()),
                    atol=1e-6,
                )

                # Changing thickness must invalidate and recompute!
                solidify_garment(upstream, {**cfg, "thicknessMm": 8}, root_path="/Scene/RetopoDress")
                self.assertEqual(spy_solid.call_count, 2)


if __name__ == "__main__":
    unittest.main()
