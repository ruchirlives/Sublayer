import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pxr import Gf, Usd, UsdGeom, UsdShade, UsdSkel

from usd_graph import compile_graph, compose_character_node, export_character_body, inspect_stage_skeletons
from hair_sim import _build_skel_context, _triangulate_mesh


class CharacterNodeTests(unittest.TestCase):
    def test_clothing_weights_project_across_a_body_triangle(self):
        import hashlib

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "body.usda")
            self._create_base_character(path)
            source = Usd.Stage.Open(path)
            body = source.GetPrimAtPath("/CharRoot/BodyMesh")
            UsdSkel.BindingAPI(body).GetJointIndicesPrimvar().Set([0, 1, 1])
            garment_stage = Usd.Stage.CreateInMemory()
            garment = UsdGeom.Mesh.Define(garment_stage, "/Garment")
            garment_stage.SetDefaultPrim(garment.GetPrim())
            garment.CreatePointsAttr([(0.5, 1.0, 0.1), (0.75, 1.0, 0.1), (1.0, 1.5, 0.1)])
            garment.CreateFaceVertexCountsAttr([3])
            garment.CreateFaceVertexIndicesAttr([0, 1, 2])
            garment.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.25))
            branch = lambda edge: "/Scene/Branch_" + hashlib.sha256(edge.encode()).hexdigest()[:16]
            stage, alive = compose_character_node([("body", source), ("cloth", garment_stage)], {
                "character": {
                    "clothingBodyPath": branch("body") + "/BodyMesh",
                    "skinnedClothing": [{"primPath": branch("cloth"), "transferWeights": True}],
                },
            })
            bound = UsdSkel.BindingAPI(stage.GetPrimAtPath(branch("cloth")))
            self.assertEqual(bound.GetInheritedSkeleton().GetPath().pathString, branch("body") + "/Skeleton")
            joints = bound.GetJointIndicesPrimvar().Get()[:2]
            weights = bound.GetJointWeightsPrimvar().Get()[:2]
            self.assertEqual(set(joints), {0, 1})
            for weight in weights:
                self.assertAlmostEqual(weight, 0.5)
            self.assertEqual(bound.GetGeomBindTransformAttr().Get().ExtractTranslation(), Gf.Vec3d(0, 0, 0.25))
            cache = UsdSkel.Cache()
            cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.TraverseInstanceProxies())
            self.assertTrue(cache.GetSkinningQuery(bound.GetPrim()).HasJointInfluences())
            self.assertFalse(garment.GetPrim().HasAPI(UsdSkel.BindingAPI))

    def _create_base_character(self, path):
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        sr = UsdSkel.Root.Define(stage, "/CharRoot")
        stage.SetDefaultPrim(sr.GetPrim())

        skel = UsdSkel.Skeleton.Define(stage, "/CharRoot/Skeleton")
        skel.CreateJointsAttr(["root", "arm"])
        skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0)),
        ])
        skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0)),
        ])

        anim = UsdSkel.Animation.Define(stage, "/CharRoot/WalkAnim")
        anim.CreateJointsAttr(["root", "arm"])
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1, 0)], 1.0)
        anim.CreateRotationsAttr().Set([Gf.Quatf(1, 0, 0, 0), Gf.Quatf(1, 0, 0, 0)], 1.0)
        anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1), Gf.Vec3h(1, 1, 1)], 1.0)

        # Frame 2: rotate arm 90 deg around Z
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1, 0)], 2.0)
        anim.CreateRotationsAttr().Set(
            [Gf.Quatf(1, 0, 0, 0), Gf.Quatf(0.70710677, 0.0, 0.0, 0.70710677)], 2.0
        )
        anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1), Gf.Vec3h(1, 1, 1)], 2.0)
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

        mesh = UsdGeom.Mesh.Define(stage, "/CharRoot/BodyMesh")
        mesh.CreatePointsAttr([
            Gf.Vec3f(0, 1, 0),
            Gf.Vec3f(1, 1, 0),
            Gf.Vec3f(1, 2, 0),
        ])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        b = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        b.CreateSkeletonRel().SetTargets([skel.GetPath()])
        b.CreateJointIndicesPrimvar(False, 1).Set([1, 1, 1])
        b.CreateJointWeightsPrimvar(False, 1).Set([1.0, 1.0, 1.0])

        stage.SetStartTimeCode(1.0)
        stage.SetEndTimeCode(2.0)
        stage.GetRootLayer().Save()

    def _create_clothing(self, path):
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        sr = UsdSkel.Root.Define(stage, "/ClothRoot")
        stage.SetDefaultPrim(sr.GetPrim())

        dup_skel = UsdSkel.Skeleton.Define(stage, "/ClothRoot/DupSkeleton")
        dup_skel.CreateJointsAttr(["root", "arm"])
        dup_skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0)),
        ])
        dup_skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.0, 0.0)),
        ])

        shirt = UsdGeom.Mesh.Define(stage, "/ClothRoot/ShirtMesh")
        shirt.CreatePointsAttr([Gf.Vec3f(1, 1, 0), Gf.Vec3f(2, 1, 0), Gf.Vec3f(1, 2, 0)])
        shirt.CreateFaceVertexCountsAttr([3])
        shirt.CreateFaceVertexIndicesAttr([0, 1, 2])
        b = UsdSkel.BindingAPI.Apply(shirt.GetPrim())
        b.CreateSkeletonRel().SetTargets([dup_skel.GetPath()])
        b.CreateJointIndicesPrimvar(False, 1).Set([1, 1, 1])
        b.CreateJointWeightsPrimvar(False, 1).Set([1.0, 1.0, 1.0])
        stage.GetRootLayer().Save()

    def _create_sword(self, path):
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/PropRoot")
        stage.SetDefaultPrim(root.GetPrim())
        sword = UsdGeom.Xform.Define(stage, "/PropRoot/Sword")
        blade = UsdGeom.Mesh.Define(stage, "/PropRoot/Sword/Blade")
        blade.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1, 0), Gf.Vec3f(0.1, 0, 0)])
        blade.CreateFaceVertexCountsAttr([3])
        blade.CreateFaceVertexIndicesAttr([0, 1, 2])
        stage.GetRootLayer().Save()

    def test_character_pose_skeleton_binding_joint_attach_and_skinned_collider(self):
        with tempfile.TemporaryDirectory() as tmp:
            char_usd = os.path.join(tmp, "char.usda")
            cloth_usd = os.path.join(tmp, "cloth.usda")
            sword_usd = os.path.join(tmp, "sword.usda")
            self._create_base_character(char_usd)
            self._create_clothing(cloth_usd)
            self._create_sword(sword_usd)

            graph = {
                "dependencies": [
                    {"id": "d-char", "kind": "usd", "path": char_usd},
                    {"id": "d-cloth", "kind": "usd", "path": cloth_usd},
                    {"id": "d-sword", "kind": "usd", "path": sword_usd},
                ],
                "nodes": [
                    {"id": "n-char", "operation": "source", "inputDependencyId": "d-char"},
                    {"id": "n-cloth", "operation": "source", "inputDependencyId": "d-cloth"},
                    {"id": "n-sword", "operation": "source", "inputDependencyId": "d-sword"},
                    {
                        "id": "n-assemble",
                        "operation": "character",
                        "character": {
                            "baseSkeletonPath": "",
                            "animationOverrides": [
                                {
                                    "id": "anim-1",
                                    "enabled": True,
                                    "skeletonPath": "",
                                    "animationPath": "WalkAnim",
                                    "mode": "pose",
                                    "poseTime": 2.0,
                                }
                            ],
                            "skeletonBindings": [
                                {
                                    "id": "skel-1",
                                    "enabled": True,
                                    "targetQuery": "*Cloth*, *Shirt*",
                                    "skeletonPath": "",
                                    "deactivateSourceSkeletons": True,
                                }
                            ],
                            "jointAttachments": [
                                {
                                    "id": "joint-1",
                                    "enabled": True,
                                    "targetQuery": "*Sword*",
                                    "skeletonPath": "",
                                    "jointName": "arm",
                                    "offsetTranslation": [0.5, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                }
                            ],
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "n-char", "target": "n-assemble"},
                    {"id": "e2", "source": "n-cloth", "target": "n-assemble"},
                    {"id": "e3", "source": "n-sword", "target": "n-assemble"},
                ],
                "targetNodeId": "n-assemble",
            }

            insp = inspect_stage_skeletons({"graph": graph})
            self.assertGreaterEqual(len(insp["skeletons"]), 1)
            self.assertGreaterEqual(len(insp["animations"]), 1)

            stage, alive, _ = compile_graph(graph)
            scene = stage.GetPrimAtPath("/Scene")
            self.assertTrue(scene.IsA(UsdSkel.Root))

            # Duplicate skeleton should be deactivated
            dup_skels = [
                p for p in stage.TraverseAll()
                if p.GetName() == "DupSkeleton"
            ]
            self.assertEqual(len(dup_skels), 1)
            self.assertFalse(dup_skels[0].IsActive())

            # ShirtMesh should be bound to CharRoot/Skeleton
            shirt_prim = next(p for p in stage.Traverse() if p.GetName() == "ShirtMesh")
            shirt_targets = UsdSkel.BindingAPI(shirt_prim).GetSkeletonRel().GetTargets()
            self.assertEqual(len(shirt_targets), 1)
            self.assertTrue(str(shirt_targets[0]).endswith("/Skeleton"))

            # Sword Xform should be attached to arm (at (0,1,0) rotated +90 deg Z) with offset (0.5,0,0) -> (0, 1.5, 0)
            sword_prim = next(p for p in stage.Traverse() if p.GetName() == "Sword")
            xc = UsdGeom.XformCache(1.0)
            sword_pos = xc.GetLocalToWorldTransform(sword_prim).Transform(Gf.Vec3d(0, 0, 0))
            self.assertAlmostEqual(sword_pos[0], 0.0, places=4)
            self.assertAlmostEqual(sword_pos[1], 1.5, places=4)
            self.assertAlmostEqual(sword_pos[2], 0.0, places=4)

            # Hair collider skinning helper should evaluate posed/skinned points at frame 1
            import numpy as np
            skel_ctx = _build_skel_context(stage)
            body_prim = next(p for p in stage.Traverse() if p.GetName() == "BodyMesh")
            pts_np, tris_np = _triangulate_mesh(UsdGeom.Mesh(body_prim), 1.0, xc, np, skel_ctx=skel_ctx)
            # Point (1, 1, 0) rotated +90 deg around Z at pivot (0, 1, 0) -> (0, 2, 0)
            self.assertAlmostEqual(float(pts_np[1][0]), 0.0, places=4)
            self.assertAlmostEqual(float(pts_np[1][1]), 2.0, places=4)

            # Export animated body USD and round-trip a simulated cloth cache back
            exported_body = os.path.join(tmp, "exported_body.usda")
            exp_res = export_character_body({"graph": graph, "outputPath": exported_body})
            self.assertTrue(os.path.isfile(exported_body))
            self.assertGreaterEqual(exp_res["meshCount"], 1)
            exp_stage = Usd.Stage.Open(exported_body)
            exp_body_mesh = next(p for p in exp_stage.Traverse() if p.IsA(UsdGeom.Mesh) and "BodyMesh" in p.GetName())
            exp_pts = UsdGeom.Mesh(exp_body_mesh).GetPointsAttr().Get(1.0)
            self.assertAlmostEqual(float(exp_pts[1][0]), 0.0, places=4)
            self.assertAlmostEqual(float(exp_pts[1][1]), 2.0, places=4)

            # Create a Z-up cm cloth cache and attach it to character root
            cloth_cache_usd = os.path.join(tmp, "md_cloth_cache.usda")
            cs = Usd.Stage.CreateNew(cloth_cache_usd)
            UsdGeom.SetStageUpAxis(cs, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(cs, 1.0)
            cr = UsdGeom.Xform.Define(cs, "/MDCloth")
            cs.SetDefaultPrim(cr.GetPrim())
            cm = UsdGeom.Mesh.Define(cs, "/MDCloth/Dress")
            cm.CreatePointsAttr().Set([Gf.Vec3f(0, 0, 100), Gf.Vec3f(10, 0, 100), Gf.Vec3f(0, 10, 100)], 1.0)
            cm.CreateFaceVertexCountsAttr([3])
            cm.CreateFaceVertexIndicesAttr([0, 1, 2])
            cs.SetStartTimeCode(1.0)
            cs.SetEndTimeCode(2.0)
            cs.GetRootLayer().Save()

            graph["dependencies"].append({"id": "d-md-cache", "kind": "usd", "path": cloth_cache_usd})
            graph["nodes"][3]["character"]["clothCaches"] = [
                {
                    "id": "cc-1",
                    "enabled": True,
                    "dependencyId": "d-md-cache",
                    "attachToRoot": True,
                    "axis": "Z",
                    "frontAxis": "preserve",
                    "scale": 0.01,
                    "timeOffset": 0.0,
                }
            ]
            stage_with_cache, _, _ = compile_graph(graph)
            dress_prim = next(p for p in stage_with_cache.Traverse() if p.GetName() == "Dress")
            self.assertIn("CharRoot/ClothCache_0", str(dress_prim.GetPath()))
            dress_world = UsdGeom.XformCache(1.0).GetLocalToWorldTransform(dress_prim).Transform(Gf.Vec3d(0, 0, 100))
            self.assertAlmostEqual(dress_world[1], 1.0, places=4)

    def _create_head_character(self, path):
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        sr = UsdSkel.Root.Define(stage, "/CharRoot")
        stage.SetDefaultPrim(sr.GetPrim())

        skel = UsdSkel.Skeleton.Define(stage, "/CharRoot/Skeleton")
        skel.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
        skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.4, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.6, 0.0)),
        ])
        skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.4, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.2, 0.0)),
        ])

        anim = UsdSkel.Animation.Define(stage, "/CharRoot/HeadTurnAnim")
        anim.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
        # Frame 1: rest pose
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1.4, 0), Gf.Vec3f(0, 0.2, 0)], 1.0)
        anim.CreateRotationsAttr().Set([Gf.Quatf(1, 0, 0, 0), Gf.Quatf(1, 0, 0, 0), Gf.Quatf(1, 0, 0, 0)], 1.0)
        anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1), Gf.Vec3h(1, 1, 1), Gf.Vec3h(1, 1, 1)], 1.0)
        # Frame 2: head rotated +90 deg around Y (local X -> -Z, local Z -> +X) and shifted +0.1 in X
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1.4, 0), Gf.Vec3f(0.1, 0.2, 0)], 2.0)
        anim.CreateRotationsAttr().Set(
            [Gf.Quatf(1, 0, 0, 0), Gf.Quatf(1, 0, 0, 0), Gf.Quatf(0.70710677, 0.0, 0.70710677, 0.0)], 2.0
        )
        anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1), Gf.Vec3h(1, 1, 1), Gf.Vec3h(1, 1, 1)], 2.0)
        UsdSkel.BindingAPI.Apply(skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])

        # Head scalp triangle at y=1.75 in rest pose, bound to joint 2 ("head")
        head_mesh = UsdGeom.Mesh.Define(stage, "/CharRoot/head_lod0_mesh")
        head_mesh.CreatePointsAttr([
            Gf.Vec3f(-0.1, 1.75, 0.0),
            Gf.Vec3f(0.1, 1.75, 0.0),
            Gf.Vec3f(0.0, 1.75, 0.2),
        ])
        head_mesh.CreateFaceVertexCountsAttr([3])
        head_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        b = UsdSkel.BindingAPI.Apply(head_mesh.GetPrim())
        b.CreateSkeletonRel().SetTargets([skel.GetPath()])
        b.CreateJointIndicesPrimvar(False, 1).Set([2, 2, 2])
        b.CreateJointWeightsPrimvar(False, 1).Set([1.0, 1.0, 1.0])

        stage.SetStartTimeCode(1.0)
        stage.SetEndTimeCode(2.0)
        stage.GetRootLayer().Save()

    def _create_groom(self, path, root_name="/GroomRoot", curve_name="HairCurves"):
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, root_name)
        stage.SetDefaultPrim(root.GetPrim())
        curves = UsdGeom.BasisCurves.Define(stage, f"{root_name}/{curve_name}")
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateCurveVertexCountsAttr([2])
        # Authored in character rest space: root sits on scalp at (0.0, 1.75, 0.05), tip extends +0.1 in X
        curves.CreatePointsAttr([
            Gf.Vec3f(0.0, 1.75, 0.05),
            Gf.Vec3f(0.1, 1.75, 0.05),
        ])
        curves.CreateWidthsAttr([0.002, 0.001])
        stage.GetRootLayer().Save()

    def test_character_head_grooms_joint_and_surface_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            char_usd = os.path.join(tmp, "head_char.usda")
            ext_groom_usd = os.path.join(tmp, "ext_hair.usda")
            up_groom_usd = os.path.join(tmp, "up_eyebrows.usda")
            self._create_head_character(char_usd)
            source = Usd.Stage.Open(char_usd)
            UsdGeom.Mesh.Define(source, "/CharRoot/head_lod0_mesh_copy")
            source.GetDefaultPrim().SetChildrenReorder(["head_lod0_mesh_copy", "head_lod0_mesh"])
            source.GetRootLayer().Save()
            self._create_groom(ext_groom_usd, "/ExtGroom", "HairCurves")
            self._create_groom(up_groom_usd, "/UpGroom", "EyebrowCurves")

            graph = {
                "dependencies": [
                    {"id": "d-char", "kind": "usd", "path": char_usd},
                    {"id": "d-ext-groom", "kind": "usd", "path": ext_groom_usd},
                    {"id": "d-up-groom", "kind": "usd", "path": up_groom_usd},
                ],
                "nodes": [
                    {"id": "n-char", "operation": "source", "inputDependencyId": "d-char"},
                    {"id": "n-up-groom", "operation": "source", "inputDependencyId": "d-up-groom"},
                    {
                        "id": "n-assemble",
                        "operation": "character",
                        "character": {
                            "baseSkeletonPath": "",
                            "animationOverrides": [],
                            "skeletonBindings": [],
                            "jointAttachments": [],
                            "clothCaches": [],
                            "headGrooms": [
                                {
                                    "id": "hg-joint",
                                    "enabled": True,
                                    "sourceMode": "file",
                                    "dependencyId": "d-ext-groom",
                                    "targetQuery": "",
                                    "attachMode": "joint",
                                    "skeletonPath": "",
                                    "headJointName": "",
                                    "preserveRestPosition": True,
                                    "headMeshPath": "",
                                    "axis": "preserve",
                                    "frontAxis": "preserve",
                                    "scale": 1.0,
                                    "offsetTranslation": [0.0, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                },
                                {
                                    "id": "hg-surface",
                                    "enabled": True,
                                    "sourceMode": "upstream",
                                    "dependencyId": None,
                                    "targetQuery": "*EyebrowCurves*",
                                    "attachMode": "surface",
                                    "skeletonPath": "",
                                    "headJointName": "",
                                    "preserveRestPosition": True,
                                    "headMeshPath": "",
                                    "axis": "preserve",
                                    "frontAxis": "preserve",
                                    "scale": 1.0,
                                    "offsetTranslation": [0.0, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                },
                            ],
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "n-char", "target": "n-assemble"},
                    {"id": "e2", "source": "n-up-groom", "target": "n-assemble"},
                ],
                "targetNodeId": "n-assemble",
            }

            stage, alive, _ = compile_graph(graph)

            # 1. Rigid head-joint groom (external file, auto-detected 'head', preserveRestPosition=True)
            hair_prim = next(p for p in stage.Traverse() if p.GetName() == "HairCurves")
            xc1 = UsdGeom.XformCache(1.0)
            xc2 = UsdGeom.XformCache(2.0)
            pts_local = UsdGeom.BasisCurves(hair_prim).GetPointsAttr().Get()
            # Frame 1 (rest pose): root stays at (0.0, 1.75, 0.05) - NO double translation!
            r1 = xc1.GetLocalToWorldTransform(hair_prim).Transform(Gf.Vec3d(pts_local[0]))
            self.assertAlmostEqual(r1[0], 0.0, places=4)
            self.assertAlmostEqual(r1[1], 1.75, places=4)
            self.assertAlmostEqual(r1[2], 0.05, places=4)
            # Frame 2: head at (0.1, 1.6, 0.0) rotated +90 deg Y.
            # Offset from head joint (0, 1.6, 0) was (0, 0.15, 0.05) -> rotated +90 deg Y -> (0.05, 0.15, 0.0)
            # Added to head pos (0.1, 1.6, 0.0) -> (0.15, 1.75, 0.0)
            r2 = xc2.GetLocalToWorldTransform(hair_prim).Transform(Gf.Vec3d(pts_local[0]))
            self.assertAlmostEqual(r2[0], 0.15, places=4)
            self.assertAlmostEqual(r2[1], 1.75, places=4)
            self.assertAlmostEqual(r2[2], 0.0, places=4)
            # Tip was at (0.1, 1.75, 0.05) -> offset (0.1, 0.15, 0.05) -> rot +90Y -> (0.05, 0.15, -0.1)
            # Added to (0.1, 1.6, 0) -> (0.15, 1.75, -0.1)
            t2 = xc2.GetLocalToWorldTransform(hair_prim).Transform(Gf.Vec3d(pts_local[1]))
            self.assertAlmostEqual(t2[0], 0.15, places=4)
            self.assertAlmostEqual(t2[1], 1.75, places=4)
            self.assertAlmostEqual(t2[2], -0.1, places=4)

            # 2. Surface-bound groom (upstream EyebrowCurves bound to auto-detected head_lod0_mesh)
            brow_prim = next(p for p in stage.Traverse() if p.GetName() == "EyebrowCurves")
            brow_pts_1 = UsdGeom.BasisCurves(brow_prim).GetPointsAttr().Get(1.0)
            brow_pts_2 = UsdGeom.BasisCurves(brow_prim).GetPointsAttr().Get(2.0)
            b_r1 = xc1.GetLocalToWorldTransform(brow_prim).Transform(Gf.Vec3d(brow_pts_1[0]))
            self.assertAlmostEqual(b_r1[0], 0.0, places=4)
            self.assertAlmostEqual(b_r1[1], 1.75, places=4)
            self.assertAlmostEqual(b_r1[2], 0.05, places=4)
            b_r2 = xc2.GetLocalToWorldTransform(brow_prim).Transform(Gf.Vec3d(brow_pts_2[0]))
            self.assertAlmostEqual(b_r2[0], 0.15, places=4)
            self.assertAlmostEqual(b_r2[1], 1.75, places=4)
            self.assertAlmostEqual(b_r2[2], 0.0, places=4)
            b_t2 = xc2.GetLocalToWorldTransform(brow_prim).Transform(Gf.Vec3d(brow_pts_2[1]))
            self.assertAlmostEqual(b_t2[0], 0.15, places=4)
            self.assertAlmostEqual(b_t2[1], 1.75, places=4)
            self.assertAlmostEqual(b_t2[2], -0.1, places=4)

            # 3. inspect_stage_skeletons reports isCurves=True on upstream curves
            insp = inspect_stage_skeletons({"graph": graph})
            curves_prims = [p for p in insp["prims"] if p.get("isCurves")]
            self.assertTrue(any("EyebrowCurves" in p["path"] for p in curves_prims))

            # 4. export_character_body strips headGrooms cleanly
            exported_body = os.path.join(tmp, "body_no_grooms.usda")
            exp_res = export_character_body({"graph": graph, "outputPath": exported_body})
            self.assertGreaterEqual(exp_res["meshCount"], 1)
            exp_stage = Usd.Stage.Open(exported_body)
            self.assertFalse(any(p.IsA(UsdGeom.BasisCurves) for p in exp_stage.Traverse()))

    def test_upstream_groom_keeps_input_placement_and_isolates_selected_curves(self):
        with tempfile.TemporaryDirectory() as tmp:
            char_usd = os.path.join(tmp, "head_char.usda")
            multi_groom_usd = os.path.join(tmp, "multi_root_groom.usda")
            self._create_head_character(char_usd)

            # Multi-root file with an already placed groom authored in centimetres.
            gs = Usd.Stage.CreateNew(multi_groom_usd)
            UsdGeom.SetStageUpAxis(gs, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(gs, 0.01)
            dummy_head = UsdGeom.Mesh.Define(gs, "/DummyHeadSphere")
            dummy_head.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0.1, 0, 0), Gf.Vec3f(0, 0.1, 0)])
            dummy_head.CreateFaceVertexCountsAttr([3])
            dummy_head.CreateFaceVertexIndicesAttr([0, 1, 2])
            # Nested non-matched parent + child curves (reproduces expired child prim on parent deactivation)
            eyebrow_group = UsdGeom.Xform.Define(gs, "/Eyebrow__Curve_")
            eyebrow_child = UsdGeom.BasisCurves.Define(gs, "/Eyebrow__Curve_/BezierCurve_002")
            eyebrow_child.CreateTypeAttr(UsdGeom.Tokens.linear)
            eyebrow_child.CreateCurveVertexCountsAttr([2])
            eyebrow_child.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(0.05, 0.0, 0.0)])
            hair = UsdGeom.BasisCurves.Define(gs, "/Hair_Line__Hair_01")
            hair.CreateTypeAttr(UsdGeom.Tokens.linear)
            hair.CreateCurveVertexCountsAttr([2])
            hair.CreatePointsAttr([Gf.Vec3f(0.0, 175.0, 5.0), Gf.Vec3f(0.0, 195.0, 5.0)])
            hair.CreateWidthsAttr([0.002, 0.001])
            gs.GetRootLayer().Save()

            graph = {
                "dependencies": [
                    {"id": "d-char", "kind": "usd", "path": char_usd},
                    {"id": "d-groom", "kind": "usd", "path": multi_groom_usd},
                ],
                "nodes": [
                    {"id": "n-char", "operation": "source", "inputDependencyId": "d-char"},
                    {"id": "n-groom", "operation": "source", "inputDependencyId": "d-groom"},
                    {
                        "id": "n-assemble",
                        "operation": "character",
                        "character": {
                            "baseSkeletonPath": "",
                            "animationOverrides": [],
                            "skeletonBindings": [],
                            "jointAttachments": [],
                            "clothCaches": [],
                            "headGrooms": [
                                {
                                    "id": "hg-iso",
                                    "enabled": True,
                                    "sourceMode": "upstream",
                                    "dependencyId": None,
                                    "targetQuery": "/Scene/_OrchFlowAsset/Hair_Line__Hair_01",
                                    "attachMode": "joint",
                                    "skeletonPath": "",
                                    "headJointName": "",
                                    "preserveRestPosition": False,
                                    "headMeshPath": "",
                                    "axis": "Z",
                                    "frontAxis": "X",
                                    "scale": 100.0,
                                    "offsetTranslation": [1.0, 2.0, 3.0],
                                    "offsetRotation": [10.0, 20.0, 30.0],
                                    "offsetScale": [2.0, 2.0, 2.0],
                                },
                            ],
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "n-char", "target": "n-assemble"},
                    {"id": "e2", "source": "n-groom", "target": "n-assemble"},
                ],
                "targetNodeId": "n-assemble",
            }

            stage, _, _ = compile_graph(graph)

            # DummyHeadSphere in the groom branch must be deactivated
            dummy_prims = [p for p in stage.TraverseAll() if p.GetName() == "DummyHeadSphere"]
            self.assertEqual(len(dummy_prims), 1)
            self.assertFalse(dummy_prims[0].IsActive())

            # Character head mesh must still be active
            head_meshes = [p for p in stage.Traverse() if p.GetName() == "head_lod0_mesh"]
            self.assertEqual(len(head_meshes), 1)
            self.assertTrue(head_meshes[0].IsActive())

            # Use the input's authored position and units even with old placement settings saved.
            hair_prim = next(p for p in stage.Traverse() if p.GetName() == "Hair_Line__Hair_01")
            pts = UsdGeom.BasisCurves(hair_prim).GetPointsAttr().Get()
            xc1 = UsdGeom.XformCache(1.0)
            p0 = xc1.GetLocalToWorldTransform(hair_prim).Transform(Gf.Vec3d(pts[0]))
            p1 = xc1.GetLocalToWorldTransform(hair_prim).Transform(Gf.Vec3d(pts[1]))
            self.assertAlmostEqual(p0[0], 0.0, places=4)
            self.assertAlmostEqual(p0[1], 1.75, places=4)
            self.assertAlmostEqual(p0[2], 0.05, places=4)
            self.assertAlmostEqual(p1[1], 1.95, places=4)

            # With no rules targeting the connected groom input, pass-through is disabled
            # (base character stays active, unreferenced groom branch is inactive),
            # while inspect_stage_skeletons still discovers its curves.
            graph_no_rules = dict(graph)
            graph_no_rules["nodes"] = [
                {**n, "character": {**n["character"], "headGrooms": []}}
                if n["id"] == "n-assemble"
                else n
                for n in graph["nodes"]
            ]
            stage_no_rules, _, _ = compile_graph(graph_no_rules)
            self.assertFalse(any(p.GetName() == "Hair_Line__Hair_01" for p in stage_no_rules.Traverse()))
            self.assertFalse(any(p.GetName() == "DummyHeadSphere" for p in stage_no_rules.Traverse()))
            self.assertTrue(any(p.GetName() == "head_lod0_mesh" for p in stage_no_rules.Traverse()))
            insp = inspect_stage_skeletons({"graph": graph_no_rules})
            self.assertTrue(any("Hair_Line__Hair_01" in p["path"] for p in insp["prims"] if p.get("isCurves")))

    def test_joint_attachment_live_gizmo(self):
        import copy
        from usd_graph import apply_live_groom_xforms, groom_xform_only_changes
        from viewport_bounds import (
            transform_gizmo_offset,
            transform_gizmo_parent_basis,
            transform_gizmo_translation,
        )

        with tempfile.TemporaryDirectory() as tmp:
            body_path = os.path.join(tmp, "body.usda")
            prop_path = os.path.join(tmp, "prop.usda")
            self._create_base_character(body_path)

            prop_stage = Usd.Stage.CreateNew(prop_path)
            UsdGeom.SetStageUpAxis(prop_stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(prop_stage, 1.0)
            p_root = UsdGeom.Xform.Define(prop_stage, "/PropRoot")
            UsdGeom.Cube.Define(prop_stage, "/PropRoot/Helmet")
            prop_stage.SetDefaultPrim(p_root.GetPrim())
            prop_stage.GetRootLayer().Save()

            graph = {
                "targetNodeId": "n-char",
                "dependencies": [
                    {"id": "d-body", "path": body_path},
                    {"id": "d-prop", "path": prop_path},
                ],
                "nodes": [
                    {"id": "n-body", "operation": "source", "inputDependencyId": "d-body"},
                    {"id": "n-prop", "operation": "source", "inputDependencyId": "d-prop"},
                    {
                        "id": "n-char",
                        "operation": "character",
                        "character": {
                            "baseSkeletonPath": "",
                            "animationOverrides": [],
                            "skeletonBindings": [],
                            "jointAttachments": [
                                {
                                    "id": "ja-1",
                                    "enabled": True,
                                    "targetQuery": "*Helmet*",
                                    "skeletonPath": "",
                                    "jointName": "arm",
                                    "offsetTranslation": [0.0, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                }
                            ],
                            "clothCaches": [],
                            "headGrooms": [],
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "n-body", "target": "n-char"},
                    {"id": "e2", "source": "n-prop", "target": "n-char"},
                ],
            }

            live_grooms = {}
            stage, _, _ = compile_graph(graph, live_grooms=live_grooms)
            self.assertIn(("joint", "n-char", "ja-1"), live_grooms)

            gt, gv = transform_gizmo_translation(graph, "joint:n-char:ja-1")
            self.assertEqual(gt, "joint:n-char:ja-1")
            self.assertEqual(gv, [0.0, 0.0, 0.0])

            offset = transform_gizmo_offset(
                stage, graph, "joint:n-char:ja-1", None, live_grooms, [0.0, 0.0, 0.0], frame=1.0
            )
            self.assertIsNotNone(offset)
            self.assertEqual(len(offset), 3)

            basis = transform_gizmo_parent_basis("joint:n-char:ja-1", live_grooms, frame=1.0)
            self.assertIsNotNone(basis)
            self.assertEqual(len(basis), 3)

            next_graph = copy.deepcopy(graph)
            next_graph["nodes"][2]["character"]["jointAttachments"][0]["offsetTranslation"] = [0.2, 0.5, -0.1]
            next_graph["nodes"][2]["character"]["jointAttachments"][0]["offsetRotation"] = [0.0, 90.0, 0.0]
            next_graph["nodes"][2]["character"]["jointAttachments"][0]["offsetScale"] = [1.5, 1.0, 1.0]

            changed = groom_xform_only_changes(graph, next_graph, live_grooms)
            self.assertIsNotNone(changed)
            self.assertEqual(changed[0][:3], ("joint", "n-char", "ja-1"))

            updates = apply_live_groom_xforms(changed, live_grooms)
            self.assertEqual(len(updates), 1)

            helmet = next(p for p in stage.Traverse() if p.GetName() == "Helmet")
            world_mat = UsdGeom.XformCache(1.0).GetLocalToWorldTransform(helmet)
            jw = live_grooms[("joint", "n-char", "ja-1")]["joint_world_samples"][0][1]
            expected_pos = jw.Transform(Gf.Vec3d(0.2, 0.5, -0.1))
            actual_pos = world_mat.ExtractTranslation()
            for i in range(3):
                self.assertAlmostEqual(actual_pos[i], expected_pos[i], places=4)

            # Verify offsetPivot rotates around pivot and Snap->Joint puts pivot at joint origin
            pivot = [0.3, -0.2, 0.1]
            pivoted_graph = copy.deepcopy(next_graph)
            pivoted_graph["nodes"][2]["character"]["jointAttachments"][0]["offsetPivot"] = pivot
            pivoted_graph["nodes"][2]["character"]["jointAttachments"][0]["offsetTranslation"] = [-0.3, 0.2, -0.1]
            pivoted_graph["nodes"][2]["character"]["jointAttachments"][0]["offsetRotation"] = [0.0, 0.0, 0.0]
            changed2 = groom_xform_only_changes(next_graph, pivoted_graph, live_grooms)
            self.assertIsNotNone(changed2)
            apply_live_groom_xforms(changed2, live_grooms)
            world_mat2 = UsdGeom.XformCache(1.0).GetLocalToWorldTransform(helmet)
            pivot_world = world_mat2.Transform(Gf.Vec3d(*pivot))
            joint_origin = jw.ExtractTranslation()
            for i in range(3):
                self.assertAlmostEqual(pivot_world[i], joint_origin[i], places=4)

            axis_graph = copy.deepcopy(graph)
            axis_rule = axis_graph["nodes"][2]["character"]["jointAttachments"][0]
            axis_rule.update(forwardAxis="-X", upAxis="Z", offsetScale=[100, 100, 100])
            changed_axes = groom_xform_only_changes(pivoted_graph, axis_graph, live_grooms)
            self.assertIsNotNone(changed_axes)
            apply_live_groom_xforms(changed_axes, live_grooms)
            world_mat3 = UsdGeom.XformCache(1.0).GetLocalToWorldTransform(helmet)
            self.assertTrue(Gf.IsClose(world_mat3.TransformDir(Gf.Vec3d(-1, 0, 0)),
                                       jw.TransformDir(Gf.Vec3d(0, 0, 100)), 1e-5))
            self.assertTrue(Gf.IsClose(world_mat3.TransformDir(Gf.Vec3d(0, 0, 1)),
                                       jw.TransformDir(Gf.Vec3d(0, 100, 0)), 1e-5))

    def test_exploded_preview_keeps_copies_detached_from_joint_updates(self):
        from usd_graph import apply_live_groom_xforms, update_rigid_character_attachments

        source = Usd.Stage.CreateInMemory()
        root = UsdSkel.Root.Define(source, '/Scene')
        source.SetDefaultPrim(root.GetPrim())
        root.AddTranslateOp().Set(Gf.Vec3d(0.2, 0, 0))
        skeleton = UsdSkel.Skeleton.Define(source, '/Scene/Skeleton')
        skeleton.CreateJointsAttr(['root', 'root/arm'])
        joints = [Gf.Matrix4d(1), Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(0, 1, 0))]
        skeleton.CreateRestTransformsAttr(joints)
        skeleton.CreateBindTransformsAttr(joints)
        UsdGeom.Cube.Define(source, '/Scene/Cuff')
        rule = {'id': 'cuff', 'enabled': True, 'targetQuery': '/Scene/Cuff',
                'jointName': 'root/arm', 'offsetScale': [0.1, 0.1, 0.1]}
        node = {'id': 'character', 'character': {'jointAttachments': [rule], 'explodedPreview': True}}
        live = {}
        stage, keepalive = compose_character_node([('source', source)], node, live_grooms=live)
        entry = live[('joint', 'character', 'cuff')]
        copy = entry['exploded_entries'][0]['dup_prim']
        self.assertEqual(copy.GetRelationship('sublayer:rigidAttachment:skeleton').GetTargets(), [])
        self.assertTrue(UsdGeom.Xformable(copy).GetResetXformStack())
        expected = Gf.Vec3d(*entry['exploded_entries'][0]['explode_pos'])

        def assert_exploded_center():
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            center = bounds.ComputeWorldBound(copy).ComputeAlignedRange().GetMidpoint()
            self.assertTrue(Gf.IsClose(center, expected, 1e-6))

        assert_exploded_center()
        updated = update_rigid_character_attachments(stage, live_grooms=live)
        self.assertEqual([str(p.GetPath()) for p in updated], ['/Scene/Cuff'])
        assert_exploded_center()
        edited = {**rule, 'offsetTranslation': [0.2, 0, 0], 'offsetScale': [0.2, 0.2, 0.2]}
        updates = apply_live_groom_xforms([('joint', 'character', 'cuff', edited)], live)
        self.assertEqual({path for path, _ in updates}, {'/Scene/Cuff', str(copy.GetPath())})
        assert_exploded_center()

        # Inserting another rule must not give the existing copy a different renderer path.
        other = {**rule, 'id': 'other', 'targetQuery': '/Scene/OtherCuff'}
        UsdGeom.Cube.Define(source, '/Scene/OtherCuff')
        next_node = {**node, 'character': {**node['character'], 'jointAttachments': [other, rule]}}
        next_live = {}
        next_stage, next_keepalive = compose_character_node([('source', source)], next_node, live_grooms=next_live)
        next_copy = next_live[('joint', 'character', 'cuff')]['exploded_entries'][0]['dup_prim']
        self.assertEqual(next_copy.GetPath(), copy.GetPath())
        self.assertEqual(len(next_stage.GetPrimAtPath('/Scene/_ExplodedPreview').GetChildren()), 2)

    def test_mirrored_joint_attachment_reflects_offset_and_follows_opposite_joint(self):
        from pose_node import apply_pose
        from usd_graph import _find_opposite_joint_index, apply_live_groom_xforms, update_rigid_character_attachments

        source = Usd.Stage.CreateInMemory()
        source.SetDefaultPrim(UsdSkel.Root.Define(source, "/Scene").GetPrim())
        skeleton = UsdSkel.Skeleton.Define(source, "/Scene/Skeleton")
        joints = ["root", "root/hand_l", "root/hand_r"]
        skeleton.CreateJointsAttr(joints)
        left = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), 25))
        left.SetTranslateOnly(Gf.Vec3d(-1, 0, 0))
        right = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -40))
        right.SetTranslateOnly(Gf.Vec3d(1, 0.1, 0))
        transforms = [Gf.Matrix4d(1), left, right]
        skeleton.CreateRestTransformsAttr(transforms)
        skeleton.CreateBindTransformsAttr(transforms)
        UsdGeom.Xform.Define(source, "/Scene/Prop")
        cube = UsdGeom.Cube.Define(source, "/Scene/Prop/Cube")
        material = UsdShade.Material.Define(source, "/Scene/PropMaterial")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        rule = {"id": "prop", "targetQuery": "/Scene/Prop", "jointName": "root/hand_l",
                "offsetTranslation": [0.25, 0.5, 0.1], "offsetRotation": [10, 20, 30]}
        original, original_alive = compose_character_node([("rig", source)], {"character": {
            "jointAttachments": [rule],
        }})
        self.assertFalse(original.GetPrimAtPath("/Scene/Prop_Mirror_1"))
        mirrored_rule = {**rule, "mirror": True}
        live = {}
        mirrored, mirrored_alive = compose_character_node([("rig", source)], {"id": "character", "character": {
            "jointAttachments": [mirrored_rule],
        }}, live_grooms=live)
        original_prop = mirrored.GetPrimAtPath("/Scene/Prop")
        self.assertEqual(original_prop.GetAttribute("sublayer:rigidAttachment:joint").Get(), "root/hand_l")
        prop = mirrored.GetPrimAtPath("/Scene/Prop_Mirror_1")
        self.assertEqual(prop.GetAttribute("sublayer:rigidAttachment:joint").Get(), "root/hand_r")
        clone_cube = mirrored.GetPrimAtPath("/Scene/Prop_Mirror_1/Cube")
        self.assertTrue(clone_cube.IsA(UsdGeom.Cube))
        bound, _ = UsdShade.MaterialBindingAPI(clone_cube).ComputeBoundMaterial()
        self.assertEqual(str(bound.GetPath()), "/Scene/PropMaterial")
        sample = Gf.Vec3d(0.2, 0.3, -0.1)
        initial = UsdGeom.XformCache().GetLocalToWorldTransform(original.GetPrimAtPath("/Scene/Prop")).Transform(sample)
        self.assertTrue(Gf.IsClose(UsdGeom.XformCache().GetLocalToWorldTransform(original_prop).Transform(sample), initial, 1e-6))
        relative = initial - left.ExtractTranslation()
        expected = right.ExtractTranslation() + Gf.Vec3d(-relative[0], relative[1], relative[2])
        self.assertTrue(Gf.IsClose(UsdGeom.XformCache().GetLocalToWorldTransform(prop).Transform(sample), expected, 1e-6))

        # Keep the pair through a downstream Character merge, then pose each side independently.
        extra = Usd.Stage.CreateInMemory()
        extra.SetDefaultPrim(UsdGeom.Xform.Define(extra, "/Scene").GetPrim())
        posed, posed_alive = compose_character_node([("assembled", mirrored), ("extra", extra)], {"character": {}})
        branch = next(p for p in posed.GetDefaultPrim().GetChildren() if p.GetChild("Skeleton"))
        skeleton_path = str(branch.GetChild("Skeleton").GetPath())
        clone_cube = branch.GetChild("Prop_Mirror_1").GetChild("Cube")
        bound, _ = UsdShade.MaterialBindingAPI(clone_cube).ComputeBoundMaterial()
        self.assertEqual(bound.GetPath(), branch.GetPath().AppendChild("PropMaterial"))
        authored = []
        for name, matrix, delta in zip(joints, transforms, (Gf.Vec3f(0), Gf.Vec3f(-3, 0, 0), Gf.Vec3f(0, 2, 0))):
            t, q, scale = UsdSkel.DecomposeTransform(matrix)
            authored.append({"name": name, "translation": list(t + delta),
                             "rotation": [q.GetReal(), *q.GetImaginary()], "scale": list(scale),
                             "translationOffset": [0, 0, 0], "rotationOffset": [0, 0, 0]})
        apply_pose(posed, {"id": "pose", "pose": {"entries": [{"id": "entry", "joints": authored}], "mappings": [
            {"id": "map", "entryId": "entry", "skeletonPath": skeleton_path},
        ]}}, {}, [])
        update_rigid_character_attachments(posed)
        actual = UsdGeom.XformCache(1).GetLocalToWorldTransform(branch.GetChild("Prop_Mirror_1")).Transform(sample)
        self.assertTrue(Gf.IsClose(actual, expected + Gf.Vec3d(0, 2, 0), 1e-6), actual)
        actual = UsdGeom.XformCache(1).GetLocalToWorldTransform(branch.GetChild("Prop")).Transform(sample)
        self.assertTrue(Gf.IsClose(actual, initial + Gf.Vec3d(-3, 0, 0), 1e-6), actual)

        delta = Gf.Vec3d(0.4, 0, 0)
        edited = {**mirrored_rule, "offsetTranslation": list(Gf.Vec3d(*rule["offsetTranslation"]) + delta)}
        apply_live_groom_xforms([("joint", "character", "prop", edited)], live)
        change = left.TransformDir(delta)
        shifted = expected + Gf.Vec3d(-change[0], change[1], change[2])
        self.assertTrue(Gf.IsClose(UsdGeom.XformCache().GetLocalToWorldTransform(prop).Transform(sample), shifted, 1e-6))
        self.assertTrue(Gf.IsClose(UsdGeom.XformCache().GetLocalToWorldTransform(original_prop).Transform(sample), initial + change, 1e-6))

        self.assertEqual(_find_opposite_joint_index(["root/LeftArm", "root/RightArm"], 0), 1)
        self.assertIsNone(_find_opposite_joint_index(["root/hand_l", "one/hand_r", "two/hand_r"], 0))

    def test_character_surface_bound_groom_persists_and_follows_downstream_zup_clip_and_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            char_usd = os.path.join(tmp, "head_char.usda")
            groom_usd = os.path.join(tmp, "hair_groom.usda")
            assembled_usd = os.path.join(tmp, "assembled_char.usda")
            zup_clip_usd = os.path.join(tmp, "zup_dance_clip.usda")

            self._create_head_character(char_usd)
            self._create_groom(groom_usd, "/GroomRoot", "HairCurves")

            # 1. Assemble character with surface-bound head groom (simulating saved .sublayer character)
            assemble_graph = {
                "dependencies": [
                    {"id": "d-char", "kind": "usd", "path": char_usd},
                    {"id": "d-groom", "kind": "usd", "path": groom_usd},
                ],
                "nodes": [
                    {"id": "n-char", "operation": "source", "inputDependencyId": "d-char"},
                    {
                        "id": "n-assemble",
                        "operation": "character",
                        "character": {
                            "baseSkeletonPath": "",
                            "animationOverrides": [],
                            "skeletonBindings": [],
                            "jointAttachments": [],
                            "clothCaches": [],
                            "headGrooms": [
                                {
                                    "id": "hg-surf",
                                    "enabled": True,
                                    "sourceMode": "file",
                                    "dependencyId": "d-groom",
                                    "targetQuery": "",
                                    "attachMode": "surface",
                                    "skeletonPath": "",
                                    "headJointName": "",
                                    "preserveRestPosition": True,
                                    "headMeshPath": "",
                                    "axis": "preserve",
                                    "frontAxis": "preserve",
                                    "scale": 1.0,
                                    "offsetTranslation": [0.0, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                },
                            ],
                        },
                    },
                ],
                "edges": [{"id": "e1", "source": "n-char", "target": "n-assemble"}],
                "targetNodeId": "n-assemble",
            }
            assembled_stage, _, _ = compile_graph(assemble_graph)
            hair_prim_0 = next(p for p in assembled_stage.Traverse() if p.GetName() == "HairCurves")
            self.assertTrue(hair_prim_0.HasRelationship("sublayer:surfaceBinding:mesh"))
            self.assertTrue(hair_prim_0.HasAttribute("sublayer:surfaceBinding:triangles"))
            self.assertTrue(hair_prim_0.HasAttribute("sublayer:surfaceBinding:barycentric"))
            self.assertTrue(hair_prim_0.HasAttribute("sublayer:surfaceBinding:coordinates"))
            assembled_stage.Flatten(False).Export(assembled_usd)

            # 2. Build a Z-up animated clip where root is rotated +90 deg X so it stands along +Z in Z-up,
            #    translating along X across frames 0, 2, 4.
            clip_stage = Usd.Stage.CreateNew(zup_clip_usd)
            UsdGeom.SetStageUpAxis(clip_stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(clip_stage, 1.0)
            clip_root = UsdSkel.Root.Define(clip_stage, "/ZClip")
            clip_stage.SetDefaultPrim(clip_root.GetPrim())
            clip_skel = UsdSkel.Skeleton.Define(clip_stage, "/ZClip/Skeleton")
            clip_skel.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
            clip_anim = UsdSkel.Animation.Define(clip_stage, "/ZClip/DanceAnim")
            clip_anim.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
            q_stand_zup = Gf.Quatf(0.70710677, 0.70710677, 0.0, 0.0)
            q_ident = Gf.Quatf(1.0, 0.0, 0.0, 0.0)
            for fr, dx in ((0.0, 0.0), (2.0, 0.5), (4.0, 1.2)):
                clip_anim.CreateTranslationsAttr().Set(
                    [Gf.Vec3f(dx, 0.0, 0.0), Gf.Vec3f(0.0, 1.4, 0.0), Gf.Vec3f(0.0, 0.2, 0.0)], fr
                )
                clip_anim.CreateRotationsAttr().Set([q_stand_zup, q_ident, q_ident], fr)
                clip_anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1)] * 3, fr)
            UsdSkel.BindingAPI.Apply(clip_skel.GetPrim()).CreateAnimationSourceRel().SetTargets([clip_anim.GetPath()])
            clip_stage.SetStartTimeCode(0.0)
            clip_stage.SetEndTimeCode(4.0)
            clip_stage.GetRootLayer().Save()

            # 3. Feed assembled character + Z-up clip into a downstream Character node (mode='clip')
            char_pose_graph = {
                "dependencies": [
                    {"id": "d-asm", "kind": "usd", "path": assembled_usd},
                    {"id": "d-clip", "kind": "usd", "path": zup_clip_usd},
                ],
                "nodes": [
                    {"id": "n-asm", "operation": "source", "inputDependencyId": "d-asm"},
                    {"id": "n-clip", "operation": "source", "inputDependencyId": "d-clip"},
                    {
                        "id": "n-char2",
                        "operation": "character",
                        "character": {
                            "baseSkeletonPath": "",
                            "animationOverrides": [
                                {
                                    "id": "ao-1",
                                    "enabled": True,
                                    "skeletonPath": "",
                                    "animationPath": "/DanceAnim",
                                    "mode": "clip",
                                    "poseTime": 0.0,
                                }
                            ],
                            "skeletonBindings": [],
                            "jointAttachments": [],
                            "clothCaches": [],
                            "headGrooms": [],
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "n-asm", "target": "n-char2"},
                    {"id": "e2", "source": "n-clip", "target": "n-char2"},
                ],
                "targetNodeId": "n-char2",
            }
            out_stage, _, _ = compile_graph(char_pose_graph)
            out_hair = next(p for p in out_stage.Traverse() if p.GetName() == "HairCurves")
            out_head = next(p for p in out_stage.Traverse() if p.GetName() == "head_lod0_mesh")
            self.assertIsNotNone(out_head)

            # Verify upright Y-up orientation and hair following head across ALL clip frames (0, 2, 4)
            for fr, expected_x in ((0.0, 0.0), (2.0, 0.5), (4.0, 1.2)):
                pts_fr = UsdGeom.BasisCurves(out_hair).GetPointsAttr().Get(fr)
                world_mat = UsdGeom.XformCache(fr).GetLocalToWorldTransform(out_hair)
                root_w = world_mat.Transform(Gf.Vec3d(pts_fr[0]))
                tip_w = world_mat.Transform(Gf.Vec3d(pts_fr[1]))
                self.assertAlmostEqual(root_w[0], expected_x, places=3)
                self.assertAlmostEqual(root_w[1], 1.75, places=3)
                self.assertAlmostEqual(root_w[2], 0.05, places=3)
                self.assertAlmostEqual(tip_w[0], expected_x + 0.1, places=3)
                self.assertAlmostEqual(tip_w[1], 1.75, places=3)
                self.assertAlmostEqual(tip_w[2], 0.05, places=3)

            # 4. Also verify downstream Pose node with external Z-up clip follows across all frames
            from usd_graph import inspect_stage_skeletons
            asm_skel_path = inspect_stage_skeletons({"graph": {
                "dependencies": [{"id": "d-asm", "kind": "usd", "path": assembled_usd}],
                "nodes": [{"id": "n-asm", "operation": "source", "inputDependencyId": "d-asm"}],
                "edges": [],
                "targetNodeId": "n-asm",
            }})["skeletons"][0]["path"]
            pose_graph = {
                "dependencies": [
                    {"id": "d-asm", "kind": "usd", "path": assembled_usd},
                    {"id": "d-clip", "kind": "usd", "path": zup_clip_usd},
                ],
                "nodes": [
                    {"id": "n-asm", "operation": "source", "inputDependencyId": "d-asm"},
                    {
                        "id": "n-pose",
                        "operation": "pose",
                        "pose": {
                            "entries": [
                                {
                                    "id": "e-zup",
                                    "name": "ZUpDance",
                                    "dependencyId": "d-clip",
                                    "animationPath": "/ZClip/DanceAnim",
                                    "mode": "clip",
                                    "poseTime": 0.0,
                                }
                            ],
                            "mappings": [
                                {
                                    "id": "m1",
                                    "skeletonPath": asm_skel_path,
                                    "entryId": "e-zup",
                                }
                            ],
                        },
                    },
                ],
                "edges": [{"id": "e1", "source": "n-asm", "target": "n-pose"}],
                "targetNodeId": "n-pose",
            }
            pose_stage, _, _ = compile_graph(pose_graph)
            pose_hair = next(p for p in pose_stage.Traverse() if p.GetName() == "HairCurves")
            for fr, expected_x in ((0.0, 0.0), (2.0, 0.5), (4.0, 1.2)):
                pts_fr = UsdGeom.BasisCurves(pose_hair).GetPointsAttr().Get(fr)
                world_mat = UsdGeom.XformCache(fr).GetLocalToWorldTransform(pose_hair)
                root_w = world_mat.Transform(Gf.Vec3d(pts_fr[0]))
                self.assertAlmostEqual(root_w[0], expected_x, places=3)
                self.assertAlmostEqual(root_w[1], 1.75, places=3)
                self.assertAlmostEqual(root_w[2], 0.05, places=3)

    def test_nested_rigid_attachments_follow_downstream_pose_and_live_edits(self):
        from pose_node import update_live_pose
        from usd_graph import update_rigid_character_attachments

        with tempfile.TemporaryDirectory() as folder:
            source_path = os.path.join(folder, "character.usda")
            self._create_head_character(source_path)
            source = Usd.Stage.Open(source_path)
            curve = UsdGeom.BasisCurves.Define(source, "/CharRoot/head_lod0_mesh/Hair")
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.CreateCurveVertexCountsAttr([2])
            curve.CreatePointsAttr([(0, 1.75, 0.05), (0.1, 1.75, 0.05)])
            UsdGeom.Cube.Define(source, "/CharRoot/FirstProp")
            source.GetRootLayer().Save()
            accessory_path = os.path.join(folder, "accessory.usda")
            accessory = Usd.Stage.CreateNew(accessory_path)
            UsdGeom.SetStageUpAxis(accessory, "Y")
            UsdGeom.SetStageMetersPerUnit(accessory, 1.0)
            accessory.SetDefaultPrim(UsdGeom.Cube.Define(accessory, "/SecondProp").GetPrim())
            accessory.GetRootLayer().Save()
            source_node = {"id": "src", "operation": "source", "inputDependencyId": "asset"}
            graph = {
                "dependencies": [{"id": "asset", "kind": "usd", "path": source_path}],
                "nodes": [source_node], "edges": [], "targetNodeId": "src",
            }
            upstream, alive, _ = compile_graph(graph)
            skeleton = next(prim for prim in upstream.Traverse() if prim.IsA(UsdSkel.Skeleton))
            groom_path = str(next(prim for prim in upstream.Traverse() if prim.IsA(UsdGeom.BasisCurves)).GetPath())
            skeleton_path = str(skeleton.GetPath())
            rule = {
                "id": "hair", "sourceMode": "upstream", "attachMode": "joint",
                "targetQuery": groom_path, "skeletonPath": skeleton_path, "preserveRestPosition": True,
            }
            graph["nodes"].append({"id": "char", "operation": "character", "character": {
                "headGrooms": [rule],
                "jointAttachments": [{"id": "first", "targetQuery": "FirstProp", "jointName": "head",
                                      "offsetTranslation": [0, 0, 0.05]}],
            }})
            graph["edges"].append({"id": "e1", "source": "src", "target": "char"})
            graph["targetNodeId"] = "char"
            character, char_alive, _ = compile_graph(graph)
            original_groom_path = groom_path
            graph["dependencies"].append({"id": "prop", "kind": "usd", "path": accessory_path})
            graph["nodes"].extend([
                {"id": "prop-source", "operation": "source", "inputDependencyId": "prop"},
                {"id": "nested", "operation": "character", "character": {
                    "jointAttachments": [{"id": "second", "targetQuery": "SecondProp", "jointName": "head",
                                          "offsetTranslation": [0.2, 0, 0], "forwardAxis": "X", "upAxis": "Z",
                                          "offsetScale": [0.01, 0.01, 0.01]}],
                }},
            ])
            graph["edges"].extend([
                {"id": "e2", "source": "char", "target": "nested"},
                {"id": "e3", "source": "prop-source", "target": "nested"},
            ])
            graph["targetNodeId"] = "nested"
            nested, nested_alive, _ = compile_graph(graph)
            anim_path = str(next(prim.GetPath() for prim in nested.Traverse() if prim.IsA(UsdSkel.Animation)))
            skeleton_path = str(next(prim.GetPath() for prim in nested.Traverse() if prim.IsA(UsdSkel.Skeleton)))
            groom_path = str(next(prim.GetPath() for prim in nested.Traverse() if prim.IsA(UsdGeom.BasisCurves)))
            prop_paths = {
                prim.GetName(): str(prim.GetPath()) for prim in nested.Traverse()
                if prim.GetName() in ("FirstProp", "SecondProp")
            }
            self.assertEqual(len(prop_paths), 2)

            def root_point(stage, frame, path=groom_path):
                prim = stage.GetPrimAtPath(path)
                point = UsdGeom.BasisCurves(prim).GetPointsAttr().Get()[0]
                return UsdGeom.XformCache(frame).GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(point))

            def prop_origin(stage, name, frame=1):
                prim = stage.GetPrimAtPath(prop_paths[name])
                return UsdGeom.XformCache(frame).GetLocalToWorldTransform(prim).ExtractTranslation()

            self.assertTrue(Gf.IsClose(root_point(nested, 1), Gf.Vec3d(0, 1.75, 0.05), 1e-5))
            entry = {"id": "entry", "animationPath": anim_path, "mode": "pose", "poseTime": 2.0}
            pose = {"id": "pose", "operation": "pose", "pose": {
                "entries": [entry], "mappings": [{"id": "row", "entryId": "entry", "skeletonPath": skeleton_path}],
            }}
            graph["nodes"].append(pose)
            graph["edges"].append({"id": "e4", "source": "nested", "target": "pose"})
            graph["targetNodeId"] = "pose"
            posed, posed_alive, _ = compile_graph(graph)
            self.assertTrue(Gf.IsClose(root_point(posed, 1), Gf.Vec3d(0.15, 1.75, 0), 1e-5))
            self.assertTrue(Gf.IsClose(root_point(posed, 2), root_point(posed, 1), 1e-5))
            self.assertTrue(Gf.IsClose(root_point(character, 1, original_groom_path), Gf.Vec3d(0, 1.75, 0.05), 1e-5))
            self.assertTrue(Gf.IsClose(prop_origin(posed, "FirstProp"), Gf.Vec3d(0.15, 1.6, 0), 1e-5))
            self.assertTrue(Gf.IsClose(prop_origin(posed, "SecondProp"), Gf.Vec3d(0.1, 1.6, -0.2), 1e-5))
            second_world = UsdGeom.XformCache(1).GetLocalToWorldTransform(posed.GetPrimAtPath(prop_paths["SecondProp"]))
            self.assertTrue(Gf.IsClose(second_world.TransformDir(Gf.Vec3d(1, 0, 0)), Gf.Vec3d(0.01, 0, 0), 1e-5))

            entry["joints"] = [
                {"name": token, "translation": translation, "rotation": [1, 0, 0, 0],
                 "scale": [1, 1, 1], "rotationOffset": [0, 0, 0], "translationOffset": [0, 0, 0]}
                for token, translation in (("root", [0, 0, 0]), ("root/neck_01", [0, 1.4, 0]),
                                           ("root/neck_01/head", [0.2, 0.2, 0]))
            ]
            targets = {}
            edited, edited_alive, _ = compile_graph(graph, live_poses=targets)
            self.assertTrue(Gf.IsClose(root_point(edited, 1), Gf.Vec3d(0.2, 1.75, 0.05), 1e-5))
            entry["joints"][-1]["translationOffset"] = [0.2, 0, 0]
            self.assertTrue(update_live_pose(pose, targets["pose"]))
            self.assertEqual({str(p.GetPath()) for p in update_rigid_character_attachments(edited)},
                             {groom_path, *prop_paths.values()})
            self.assertTrue(Gf.IsClose(root_point(edited, 1), Gf.Vec3d(0.4, 1.75, 0.05), 1e-5))
            self.assertTrue(Gf.IsClose(prop_origin(edited, "FirstProp"), Gf.Vec3d(0.4, 1.6, 0.05), 1e-5))
            self.assertTrue(Gf.IsClose(prop_origin(edited, "SecondProp"), Gf.Vec3d(0.6, 1.6, 0), 1e-5))
            self.assertFalse(curve.GetPrim().HasRelationship("sublayer:rigidAttachment:skeleton"))

    def test_head_grooms_use_an_already_posed_input_as_the_attachment_reference(self):
        from pxr import Vt

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "posed_character.usda")
            self._create_head_character(path)
            source = Usd.Stage.Open(path)
            animation = UsdSkel.Animation.Get(source, "/CharRoot/HeadTurnAnim")
            animation.GetTranslationsAttr().Set(Vt.Vec3fArray([(0, 0, 0), (0, 1.4, 0), (0.35, 0.2, 0)]))
            animation.GetRotationsAttr().Set(animation.GetRotationsAttr().Get(1))
            animation.GetScalesAttr().Set(animation.GetScalesAttr().Get(1))
            rules = []
            for mode in ("joint", "surface"):
                groom_path = "/CharRoot/" + mode
                groom = UsdGeom.BasisCurves.Define(source, groom_path)
                groom.CreateTypeAttr(UsdGeom.Tokens.linear)
                groom.CreateCurveVertexCountsAttr([2])
                groom.CreatePointsAttr([(0.35, 1.75, 0.05), (0.45, 1.75, 0.05)])
                rules.append({"id": mode, "sourceMode": "upstream", "attachMode": mode, "targetQuery": groom_path})
            composed, keepalive = compose_character_node(
                [("character", source)], {"character": {"headGrooms": rules}},
            )
            for mode in ("joint", "surface"):
                with self.subTest(mode=mode):
                    groom = UsdGeom.BasisCurves.Get(composed, "/CharRoot/" + mode)
                    for tc, x in ((Usd.TimeCode.Default(), 0.35), (Usd.TimeCode(1), 0.0)):
                        xform = UsdGeom.XformCache(tc).GetLocalToWorldTransform(groom.GetPrim())
                        root = xform.Transform(Gf.Vec3d(groom.GetPointsAttr().Get(tc)[0]))
                        self.assertTrue(Gf.IsClose(root, Gf.Vec3d(x, 1.75, 0.05), 1e-5), root)

    def test_disk_cache_versions_bump_for_anim_align_surface_hair_and_fbx(self):
        from usd_graph import _generated_stage_cache_versions, _compiled_graph_cache_paths

        self.assertEqual(_generated_stage_cache_versions([{"operation": "source"}]), {})
        self.assertEqual(
            _generated_stage_cache_versions([{"operation": "character"}]),
            {"animAlignSurfaceHairVersion": 2, "rigidHeadGroomVersion": 2, "characterInheritanceVersion": 2},
        )
        self.assertEqual(
            _generated_stage_cache_versions([{"operation": "pose"}]),
            {"animAlignSurfaceHairVersion": 2, "rigidHeadGroomVersion": 2},
        )
        self.assertEqual(
            _generated_stage_cache_versions([{"operation": "hair"}]),
            {"surfaceBindingPersistVersion": 4, "staticBoundHairSampleVersion": 2},
        )
        self.assertEqual(
            _generated_stage_cache_versions([{"operation": "fur"}]),
            {"surfaceBindingPersistVersion": 4},
        )

        with tempfile.TemporaryDirectory() as tmp:
            fbx_p = os.path.join(tmp, "anim.fbx")
            sub_p = os.path.join(tmp, "char.sublayer")
            usd_p = os.path.join(tmp, "char.usda")
            for p in (fbx_p, sub_p, usd_p):
                with open(p, "w", encoding="utf-8") as f:
                    f.write("placeholder")

            def _paths_for(dep_path, op):
                graph = {
                    "dependencies": [{"id": "d1", "path": dep_path}],
                    "nodes": [
                        {"id": "n1", "operation": "source", "inputDependencyId": "d1"},
                        {"id": "n2", "operation": op},
                    ],
                    "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
                }
                lookup = {n["id"]: n for n in graph["nodes"]}
                files = {"d1": dep_path}
                return _compiled_graph_cache_paths(graph, {"n1", "n2"}, lookup, files, "n2")

            _, u_fbx, _ = _paths_for(fbx_p, "character")
            _, u_sub, _ = _paths_for(sub_p, "character")
            _, u_usd_char, _ = _paths_for(usd_p, "character")
            _, u_usd_hair, _ = _paths_for(usd_p, "hair")
            self.assertEqual(len({u_fbx, u_sub, u_usd_char, u_usd_hair}), 4)

    def test_downstream_transform_moves_reset_xform_bound_hair(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_usd = os.path.join(tmp, "char_with_reset_hair.usda")
            s = Usd.Stage.CreateNew(src_usd)
            UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(s, 1.0)
            root = UsdGeom.Xform.Define(s, "/CharRoot")
            root.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))
            s.SetDefaultPrim(root.GetPrim())
            head = UsdGeom.Mesh.Define(s, "/CharRoot/Head")
            head.CreatePointsAttr([Gf.Vec3f(0, 100, 0), Gf.Vec3f(20, 100, 0), Gf.Vec3f(0, 120, 0)])
            head.CreateFaceVertexCountsAttr([3])
            head.CreateFaceVertexIndicesAttr([0, 1, 2])
            hair = UsdGeom.BasisCurves.Define(s, "/CharRoot/HairCurves")
            UsdGeom.Xformable(hair.GetPrim()).SetResetXformStack(True)
            hair.CreateTypeAttr(UsdGeom.Tokens.linear)
            hair.CreateCurveVertexCountsAttr([2])
            hair.CreatePointsAttr([Gf.Vec3f(0.0, 1.0, 0.0), Gf.Vec3f(0.0, 1.3, 0.0)])
            hair.CreateWidthsAttr([0.002, 0.001])
            s.GetRootLayer().Save()

            graph = {
                "targetNodeId": "n-grp",
                "dependencies": [{"id": "d-src", "path": src_usd}],
                "nodes": [
                    {"id": "n-src", "operation": "source", "inputDependencyId": "d-src"},
                    {
                        "id": "n-xf",
                        "operation": "transform",
                        "transform": {
                            "translation": [2.0, 0.5, -1.0],
                            "rotation": [0.0, 0.0, 0.0],
                            "scale": [1.0, 1.0, 1.0],
                        },
                    },
                    {"id": "n-grp", "operation": "group", "groupName": "Group"},
                ],
                "edges": [
                    {"id": "e1", "source": "n-src", "target": "n-xf"},
                    {"id": "e2", "source": "n-xf", "target": "n-grp"},
                ],
            }
            live_transforms = {}
            stage, _, _ = compile_graph(graph, live_transforms=live_transforms)
            curves = next(p for p in stage.Traverse() if p.GetName() == "HairCurves")
            self.assertFalse(UsdGeom.Xformable(curves).GetResetXformStack())
            pts = UsdGeom.BasisCurves(curves).GetPointsAttr().Get()
            world_mat = UsdGeom.XformCache().GetLocalToWorldTransform(curves)
            p0_world = world_mat.Transform(Gf.Vec3d(pts[0]))
            self.assertAlmostEqual(p0_world[0], 2.0, places=4)
            self.assertAlmostEqual(p0_world[1], 1.5, places=4)
            self.assertAlmostEqual(p0_world[2], -1.0, places=4)
            # World linear scale must remain 1.0 (not shrunk by 0.01 parent scale) so hair widths stay visible
            self.assertAlmostEqual(world_mat.GetRow3(0).GetLength(), 1.0, places=4)

    def test_raycast_stroke_polygons_centers_inside_volume_and_aligns_y(self):
        from viewport_bounds import raycast_stroke_polygons

        # Build a closed box ("arm") spanning x in [-0.5, 0.5], y in [0.9, 1.1], z in [-0.1, 0.1]
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        mesh = UsdGeom.Mesh.Define(stage, "/Scene/Arm")
        mesh.CreatePointsAttr([
            Gf.Vec3f(-0.5, 0.9, -0.1), Gf.Vec3f(0.5, 0.9, -0.1),
            Gf.Vec3f(0.5, 1.1, -0.1), Gf.Vec3f(-0.5, 1.1, -0.1),
            Gf.Vec3f(-0.5, 0.9,  0.1), Gf.Vec3f(0.5, 0.9,  0.1),
            Gf.Vec3f(0.5, 1.1,  0.1), Gf.Vec3f(-0.5, 1.1,  0.1),
        ])
        mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
        mesh.CreateFaceVertexIndicesAttr([
            4, 5, 6, 7,  # +Z front
            1, 0, 3, 2,  # -Z back
            0, 4, 7, 3,  # -X
            5, 1, 2, 6,  # +X
            3, 7, 6, 2,  # +Y
            0, 1, 5, 4,  # -Y
        ])

        # Cast 9 parallel rays from z=+2 toward -Z along x from -0.4 to +0.4 at y=1.0
        ray_origins = [(-0.4 + 0.8 * (k / 8.0), 1.0, 2.0) for k in range(9)]
        ray_dirs = [(0.0, 0.0, -1.0) for _ in range(9)]
        res = raycast_stroke_polygons(stage, ray_origins, ray_dirs, 0.0, camera_forward=(0.0, 0.0, -1.0))
        self.assertIsNotNone(res)
        # Centered inside the arm (z == 0.0, not on the front z == +0.1 face!)
        self.assertAlmostEqual(res["center"][0], 0.0, places=4)
        self.assertAlmostEqual(res["center"][1], 1.0, places=4)
        self.assertAlmostEqual(res["center"][2], 0.0, places=4)
        # Column 1 (Y axis) aligns with the +X stroke direction
        y_axis = [res["basis"][0][1], res["basis"][1][1], res["basis"][2][1]]
        self.assertAlmostEqual(y_axis[0], 1.0, places=4)
        self.assertAlmostEqual(y_axis[1], 0.0, places=4)
        self.assertAlmostEqual(y_axis[2], 0.0, places=4)

    def test_apply_hair_simulation_defers_warp_when_no_curves_match(self):
        from unittest.mock import patch
        from pxr import Usd, UsdGeom
        import hair_sim

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.Mesh.Define(stage, "/Scene/Head")
        cfg = {
            "simEnabled": True,
            "simMode": "static",
            "targetQuery": "/Scene/DoesNotExist",
        }
        with patch.object(hair_sim, "_ensure_warp", side_effect=AssertionError("_ensure_warp must not run")) as ensure_mock:
            hair_sim.apply_hair_simulation(stage, cfg, lambda q, p: q == p)
        ensure_mock.assert_not_called()

    def test_update_surface_bound_hair_non_uniform_and_time_varying_xform(self):
        import numpy as np
        from pxr import Gf, Usd, UsdGeom
        from usd_graph import persist_surface_binding, update_surface_bound_hair

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetStartTimeCode(0.0)
        stage.SetEndTimeCode(2.0)

        mesh = UsdGeom.Mesh.Define(stage, "/Scene/Scalp")
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        pts_attr = mesh.CreatePointsAttr()
        pts_attr.Set([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)], 0.0)
        pts_attr.Set([(0.0, 2.0, 0.0), (1.0, 2.0, 0.0), (0.0, 2.0, 1.0)], 2.0)

        # Two strands with non-uniform vertex counts (2 and 3) under a time-varying parent xform
        holder = UsdGeom.Xform.Define(stage, "/Scene/HairHolder")
        t_op = holder.AddTranslateOp()
        t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0), 0.0)
        t_op.Set(Gf.Vec3d(3.0, 0.0, 0.0), 2.0)
        curves = UsdGeom.BasisCurves.Define(stage, "/Scene/HairHolder/Curves")
        curves.CreateCurveVertexCountsAttr([2, 3])
        curves.CreatePointsAttr().Set([(0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.2, 0.0)], 0.0)

        tris = np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
        bary = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float32)
        c_t = np.zeros((5, 1), dtype=np.float32)
        c_b = np.zeros((5, 1), dtype=np.float32)
        c_n = np.array([[0.0], [0.1], [0.0], [0.1], [0.2]], dtype=np.float32)
        persist_surface_binding(curves.GetPrim(), mesh.GetPrim(), tris, bary, c_t, c_b, c_n)

        updates = update_surface_bound_hair(stage, frame=0.0, all_timecodes=True)
        self.assertEqual(len(updates), 1)

        pts_f0 = UsdGeom.BasisCurves(curves.GetPrim()).GetPointsAttr().Get(0.0)
        pts_f2 = UsdGeom.BasisCurves(curves.GetPrim()).GetPointsAttr().Get(2.0)
        xf0 = UsdGeom.XformCache(0.0).GetLocalToWorldTransform(curves.GetPrim())
        xf2 = UsdGeom.XformCache(2.0).GetLocalToWorldTransform(curves.GetPrim())
        root0_w = xf0.Transform(Gf.Vec3d(pts_f0[2]))
        root2_w = xf2.Transform(Gf.Vec3d(pts_f2[2]))
        self.assertAlmostEqual(root0_w[0], 0.5, places=4)
        self.assertAlmostEqual(root0_w[1], 0.0, places=4)
        self.assertAlmostEqual(root2_w[0], 0.5, places=4)
        self.assertAlmostEqual(root2_w[1], 2.0, places=4)

    def test_clothing_weight_transfer_uses_current_pose_as_rest_pose(self):
        import hashlib
        import numpy as np
        from pxr import Vt

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "body.usda")
            self._create_base_character(path)
            source = Usd.Stage.Open(path)

            # At frame 2, arm joint at (0, 1, 0) is rotated +90 deg around Z:
            # Body triangle [(0,1,0), (1,1,0), (1,2,0)] rotates to [(0,1,0), (0,2,0), (-1,2,0)].
            # Drape clothing directly over the POSED frame-2 arm (not the frame-1 T-pose!).
            posed_cloth_pts = [
                Gf.Vec3f(-0.1, 1.4, 0.05),
                Gf.Vec3f(-0.2, 1.8, 0.05),
                Gf.Vec3f(-0.6, 1.8, 0.05),
            ]
            garment_stage = Usd.Stage.CreateInMemory()
            garment = UsdGeom.Mesh.Define(garment_stage, "/Garment")
            garment_stage.SetDefaultPrim(garment.GetPrim())
            garment.CreatePointsAttr(posed_cloth_pts)
            garment.CreateFaceVertexCountsAttr([3])
            garment.CreateFaceVertexIndicesAttr([0, 1, 2])

            branch = lambda edge: "/Scene/Branch_" + hashlib.sha256(edge.encode()).hexdigest()[:16]
            stage, alive = compose_character_node(
                [("body", source), ("cloth", garment_stage)],
                {
                    "character": {
                        "clothingBodyPath": branch("body") + "/BodyMesh",
                        "skinnedClothing": [
                            {
                                "primPath": branch("cloth"),
                                "transferWeights": True,
                                "transferFrame": 2.0,
                            }
                        ],
                    },
                },
                frame=2.0,
            )

            cloth_prim = stage.GetPrimAtPath(branch("cloth"))
            skel_prim = stage.GetPrimAtPath(branch("body") + "/Skeleton")
            cache = UsdSkel.Cache()
            cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.TraverseInstanceProxies())
            skel_q = cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
            skin_q = cache.GetSkinningQuery(cloth_prim)
            self.assertTrue(skin_q.HasJointInfluences())

            # 1. Skinning the clothing at frame 2 (the transfer pose) must land EXACTLY on posed_cloth_pts
            pts_f2 = Vt.Vec3fArray(UsdGeom.Mesh(cloth_prim).GetPointsAttr().Get())
            xf_f2 = skel_q.ComputeSkinningTransforms(2.0)
            skin_q.ComputeSkinnedPoints(xf_f2, pts_f2, 2.0)
            np.testing.assert_allclose(
                np.asarray(pts_f2, dtype=np.float64),
                np.asarray(posed_cloth_pts, dtype=np.float64),
                atol=1e-4,
            )

            # 2. Skinning the clothing at frame 1 (unrotated arm) must rotate it -90 deg around (0,1,0)
            pts_f1 = Vt.Vec3fArray(UsdGeom.Mesh(cloth_prim).GetPointsAttr().Get())
            xf_f1 = skel_q.ComputeSkinningTransforms(1.0)
            skin_q.ComputeSkinnedPoints(xf_f1, pts_f1, 1.0)
            # (-0.1, 1.4, 0.05) relative to (0,1,0) is (-0.1, 0.4, 0.05); rotated -90 deg Z -> (0.4, 0.1, 0.05) -> (0.4, 1.1, 0.05)
            expected_f1_0 = np.array([0.4, 1.1, 0.05], dtype=np.float64)
            np.testing.assert_allclose(
                np.asarray(pts_f1[0], dtype=np.float64),
                expected_f1_0,
                atol=1e-4,
            )

    def test_clothing_patterns_transfer_only_matching_meshes(self):
        import hashlib
        from usd_graph import query_scene_children

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "body.usda")
            self._create_base_character(path)
            source = Usd.Stage.Open(path)
            garments = Usd.Stage.CreateInMemory()
            garments.SetDefaultPrim(UsdGeom.Xform.Define(garments, "/Garments").GetPrim())
            for name in ("CoatOuter", "CoatLining", "Belt"):
                mesh = UsdGeom.Mesh.Define(garments, f"/Garments/{name}")
                mesh.CreatePointsAttr([(0, 1, 0.1), (1, 1, 0.1), (1, 2, 0.1)])
                mesh.CreateFaceVertexCountsAttr([3])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            UsdGeom.Xform.Define(garments, "/Garments/CoatGroup")

            def branch(edge):
                return "/Scene/Branch_" + hashlib.sha256(edge.encode()).hexdigest()[:16]

            inputs = [("body", source), ("garments", garments)]
            clothing_path = branch("garments")
            body_path = branch("body") + "/BodyMesh"
            pattern = {"meshPattern": "^Coat.*$", "transferWeights": True, "transferFrame": 1.0}
            rows = [pattern, {"primPath": clothing_path + "/CoatLining", "transferWeights": True, "transferFrame": 1.0}]
            node = {"character": {"clothingBodyPath": body_path, "skinnedClothing": rows}}
            stage, alive = compose_character_node(inputs, node)
            for name in ("CoatOuter", "CoatLining"):
                prim = stage.GetPrimAtPath(clothing_path + "/" + name)
                self.assertEqual(
                    str(UsdSkel.BindingAPI(prim).GetInheritedSkeleton().GetPath()),
                    branch("body") + "/Skeleton",
                )
            self.assertFalse(stage.GetPrimAtPath(clothing_path + "/Belt").IsActive())
            self.assertFalse(stage.GetPrimAtPath(clothing_path + "/CoatGroup").IsActive())
            self.assertFalse(garments.GetPrimAtPath("/Garments/CoatOuter").HasAPI(UsdSkel.BindingAPI))

            inspected, inspected_alive = compose_character_node(inputs, {**node, "_inspectCharacterInputs": True})
            children = query_scene_children(inspected, {"parent": clothing_path})["children"]
            self.assertIn(("Belt", "Mesh"), [(child["name"], child["type"]) for child in children])

            # A path wildcard can also match the body. Only the garment targets receive new weights.
            rows[:] = [{**pattern, "meshPattern": "/Scene/*/*"}]
            stage, alive = compose_character_node(inputs, node)
            self.assertTrue(UsdSkel.BindingAPI(stage.GetPrimAtPath(clothing_path + "/Belt")).GetInheritedSkeleton())
            self.assertTrue(stage.GetPrimAtPath(body_path).IsActive())

            rows.append({"primPath": clothing_path + "/Belt", "transferWeights": True, "transferFrame": 2.0})
            with self.assertRaisesRegex(ValueError, "conflicting weight transfers"):
                compose_character_node(inputs, node)

    def test_nested_characters_keep_upstream_attachments_and_generate_separate_grooms(self):
        import hashlib

        def branch(edge):
            return "/Scene/Branch_" + hashlib.sha256(edge.encode()).hexdigest()[:16]

        with tempfile.TemporaryDirectory() as folder:
            rig_path = os.path.join(folder, "rig.usda")
            first_groom_path = os.path.join(folder, "first.usda")
            second_groom_path = os.path.join(folder, "second.usda")
            self._create_head_character(rig_path)
            self._create_groom(first_groom_path, curve_name="FirstHair")
            self._create_groom(second_groom_path, curve_name="SecondHair")
            rig = Usd.Stage.Open(rig_path)
            prop = Usd.Stage.CreateInMemory()
            prop.SetDefaultPrim(UsdGeom.Xform.Define(prop, "/Prop").GetPrim())
            UsdGeom.Cube.Define(prop, "/Prop/Crown")
            files = {"first": first_groom_path, "second": second_groom_path}
            joint = "root/neck_01/head"
            first, first_alive = compose_character_node([("rig", rig), ("prop", prop)], {"character": {
                "jointAttachments": [{"targetQuery": "Crown", "jointName": joint}],
                "headGrooms": [{"dependencyId": "first"}],
            }}, files=files)
            prop_path = branch("prop") + "/Crown"
            skeleton_path = branch("rig") + "/Skeleton"
            first_groom = "/Scene/HeadGroom_0/FirstHair"
            self.assertTrue(first.GetPrimAtPath(prop_path).IsActive())
            self.assertTrue(first.GetPrimAtPath(first_groom))

            second, second_alive = compose_character_node([("previous", first)], {"character": {
                "headGrooms": [{"dependencyId": "second", "skeletonPath": skeleton_path}],
            }}, files=files)
            second_groom = "/Scene/HeadGroom_1/SecondHair"
            self.assertTrue(second.GetPrimAtPath(prop_path).IsActive())
            self.assertTrue(second.GetPrimAtPath(first_groom))
            self.assertTrue(second.GetPrimAtPath(second_groom))
            self.assertFalse(first.GetPrimAtPath(second_groom))
            self.assertEqual(
                UsdGeom.XformCache(2.0).GetLocalToWorldTransform(second.GetPrimAtPath(prop_path)),
                UsdGeom.XformCache(2.0).GetLocalToWorldTransform(first.GetPrimAtPath(prop_path)),
            )

            # Choose a different base skeleton at the next merge. The connected
            # Character must still keep its previous props and generated grooms.
            third, third_alive = compose_character_node([("assembled", second), ("new_rig", rig)], {"character": {
                "baseSkeletonPath": branch("new_rig") + "/Skeleton",
            }})
            for inherited_path in (prop_path, first_groom, second_groom, skeleton_path):
                prim = third.GetPrimAtPath(branch("assembled") + inherited_path.removeprefix("/Scene"))
                self.assertTrue(prim and prim.IsActive(), inherited_path)

            inherited, inherited_alive = compose_character_node([("new_rig", rig), ("assembled", second)], {
                "character": {"headGrooms": [{"dependencyId": "second"}]},
            }, files=files)
            bound_skeleton = inherited.GetPrimAtPath("/Scene/HeadGroom_0").GetRelationship("sublayer:rigidAttachment:skeleton")
            self.assertEqual(str(bound_skeleton.GetTargets()[0]), branch("assembled") + skeleton_path.removeprefix("/Scene"))

    def test_single_input_empty_character_node_preserves_paths_and_is_noop_diff(self):
        from ovstage_sync import OvstageSyncEngine

        with tempfile.TemporaryDirectory() as folder:
            body_path = os.path.join(folder, "body.usda")
            self._create_base_character(body_path)

            base_graph = {
                "dependencies": [{"id": "d-body", "kind": "usd", "path": body_path}],
                "nodes": [
                    {"id": "n-src", "operation": "source", "inputDependencyId": "d-body"},
                    {"id": "n-char", "operation": "character", "character": {}},
                ],
                "edges": [{"id": "e1", "source": "n-src", "target": "n-char"}],
                "targetNodeId": "n-src",
            }
            src_stage, src_alive, _ = compile_graph(base_graph)
            char_graph = dict(base_graph, targetNodeId="n-char")
            char_stage, char_alive, _ = compile_graph(char_graph)

            # Must NOT wrap single-input empty Character node in /Scene/Branch_*
            self.assertFalse(any("Branch_" in str(p.GetPath()) for p in char_stage.Traverse()))
            engine = OvstageSyncEngine()
            engine.capture_baseline(src_stage, 1.0)
            diff = engine.compute_diff(char_stage, 1.0)
            self.assertTrue(diff.is_noop, f"Expected noop diff, got full={diff.requires_full_repopulate}: {diff.structural_paths}")
            self.assertFalse(diff.requires_full_repopulate)
            self.assertEqual(diff.structural_paths, [])

    def test_clothing_weight_transfer_voxel_heat_posed_rest(self):
        import hashlib
        import numpy as np
        from pxr import Vt

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "body.usda")
            self._create_base_character(path)
            source = Usd.Stage.Open(path)

            posed_cloth_pts = [
                Gf.Vec3f(-0.1, 1.4, 0.05),
                Gf.Vec3f(-0.2, 1.8, 0.05),
                Gf.Vec3f(-0.6, 1.8, 0.05),
            ]
            garment_stage = Usd.Stage.CreateInMemory()
            garment = UsdGeom.Mesh.Define(garment_stage, "/Garment")
            garment_stage.SetDefaultPrim(garment.GetPrim())
            garment.CreatePointsAttr(posed_cloth_pts)
            garment.CreateFaceVertexCountsAttr([3])
            garment.CreateFaceVertexIndicesAttr([0, 1, 2])

            branch = lambda edge: "/Scene/Branch_" + hashlib.sha256(edge.encode()).hexdigest()[:16]
            stage, alive = compose_character_node(
                [("body", source), ("cloth", garment_stage)],
                {
                    "character": {
                        "clothingBodyPath": branch("body") + "/BodyMesh",
                        "skinnedClothing": [
                            {
                                "primPath": branch("cloth"),
                                "transferWeights": True,
                                "transferFrame": 2.0,
                                "transferMode": "voxelHeat",
                            }
                        ],
                    },
                },
                frame=2.0,
            )

            cloth_prim = stage.GetPrimAtPath(branch("cloth"))
            skel_prim = stage.GetPrimAtPath(branch("body") + "/Skeleton")
            cache = UsdSkel.Cache()
            cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.TraverseInstanceProxies())
            skel_q = cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
            skin_q = cache.GetSkinningQuery(cloth_prim)
            self.assertTrue(skin_q.HasJointInfluences())

            # Skinning at frame 2 (transfer pose) must match posed_cloth_pts with zero pop
            pts_f2 = Vt.Vec3fArray(UsdGeom.Mesh(cloth_prim).GetPointsAttr().Get())
            xf_f2 = skel_q.ComputeSkinningTransforms(2.0)
            skin_q.ComputeSkinnedPoints(xf_f2, pts_f2, 2.0)
            np.testing.assert_allclose(
                np.asarray(pts_f2, dtype=np.float64),
                np.asarray(posed_cloth_pts, dtype=np.float64),
                atol=1e-4,
            )

    def test_merge_skeletons_single_stage_blender_style_per_mesh_joints(self):
        import numpy as np
        from pxr import Vt

        # Single USD/Blender-style stage with two separate skeletons (Body + Head)
        # where HeadMesh uses per-mesh skel:joints and has a unique facial joint (jaw).
        src = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(src, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(src, 1.0)
        root = UsdGeom.Xform.Define(src, "/BlenderScene")
        src.SetDefaultPrim(root.GetPrim())

        body_skel = UsdSkel.Skeleton.Define(src, "/BlenderScene/BodyArmature")
        body_skel.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
        body_skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.1, 0.0)),
        ])
        body_skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.6, 0.0)),
        ])
        anim = UsdSkel.Animation.Define(src, "/BlenderScene/BodyAnim")
        anim.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
        # Frame 1: rest; Frame 2: rotate neck_01 +90 deg around Z
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1.5, 0), Gf.Vec3f(0, 0.1, 0)], 1.0)
        anim.CreateRotationsAttr().Set([Gf.Quatf(1, 0, 0, 0), Gf.Quatf(1, 0, 0, 0), Gf.Quatf(1, 0, 0, 0)], 1.0)
        anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1)] * 3, 1.0)
        anim.CreateTranslationsAttr().Set([Gf.Vec3f(0, 0, 0), Gf.Vec3f(0, 1.5, 0), Gf.Vec3f(0, 0.1, 0)], 2.0)
        anim.CreateRotationsAttr().Set(
            [Gf.Quatf(1, 0, 0, 0), Gf.Quatf(0.70710677, 0.0, 0.0, 0.70710677), Gf.Quatf(1, 0, 0, 0)], 2.0
        )
        anim.CreateScalesAttr().Set([Gf.Vec3h(1, 1, 1)] * 3, 2.0)
        UsdSkel.BindingAPI.Apply(body_skel.GetPrim()).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        src.SetStartTimeCode(1.0)
        src.SetEndTimeCode(2.0)

        head_skel = UsdSkel.Skeleton.Define(src, "/BlenderScene/HeadArmature")
        head_skel.CreateJointsAttr(["neck_01", "neck_01/head", "neck_01/head/jaw"])
        head_skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.1, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.05, 0.05)),
        ])
        head_skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.6, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.65, 0.05)),
        ])

        head_mesh = UsdGeom.Mesh.Define(src, "/BlenderScene/HeadMesh")
        head_mesh.CreatePointsAttr([Gf.Vec3f(0.0, 1.7, 0.0), Gf.Vec3f(0.1, 1.7, 0.0), Gf.Vec3f(0.0, 1.8, 0.0)])
        head_mesh.CreateFaceVertexCountsAttr([3])
        head_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        hb = UsdSkel.BindingAPI.Apply(head_mesh.GetPrim())
        hb.CreateSkeletonRel().SetTargets([head_skel.GetPath()])
        # Per-mesh skel:joints referencing only jaw (like Blender USD exporter)
        hb.CreateJointsAttr(["neck_01/head/jaw"])
        hb.CreateJointIndicesPrimvar(False, 1).Set([0, 0, 0])
        hb.CreateJointWeightsPrimvar(False, 1).Set([1.0, 1.0, 1.0])

        stage, alive = compose_character_node(
            [("single", src)],
            {
                "character": {
                    "baseSkeletonPath": "/BlenderScene/BodyArmature",
                    "skeletonMerges": [
                        {
                            "id": "m1",
                            "enabled": True,
                            "baseSkeletonPath": "/BlenderScene/BodyArmature",
                            "attachedSkeletonPath": "/BlenderScene/HeadArmature",
                            "alignToAnchor": True,
                        }
                    ],
                }
            },
        )

        merged_skel = UsdSkel.Skeleton(stage.GetPrimAtPath("/BlenderScene/BodyArmature"))
        joints = list(merged_skel.GetJointsAttr().Get())
        self.assertEqual(joints, ["root", "root/neck_01", "root/neck_01/head", "root/neck_01/head/jaw"])
        self.assertFalse(stage.GetPrimAtPath("/BlenderScene/HeadArmature").IsActive())

        rebound_mesh = stage.GetPrimAtPath("/BlenderScene/HeadMesh")
        rebound_b = UsdSkel.BindingAPI(rebound_mesh)
        self.assertEqual(rebound_b.GetInheritedSkeleton().GetPath().pathString, "/BlenderScene/BodyArmature")
        self.assertEqual(list(rebound_b.GetJointsAttr().Get()), ["root/neck_01/head/jaw"])

        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.TraverseInstanceProxies())
        skel_q = cache.GetSkelQuery(merged_skel)
        skin_q = cache.GetSkinningQuery(rebound_mesh)

        # At frame 2, neck_01 (at y=1.5) rotates +90 deg around Z:
        # point (0, 1.7, 0) is +0.2 in Y above neck_01 -> rotates to (-0.2, 1.5, 0)
        pts = Vt.Vec3fArray(UsdGeom.Mesh(rebound_mesh).GetPointsAttr().Get())
        skin_q.ComputeSkinnedPoints(skel_q.ComputeSkinningTransforms(2.0), pts, 2.0)
        np.testing.assert_allclose(np.asarray(pts[0], dtype=np.float64), [-0.2, 1.5, 0.0], atol=1e-4)

    def test_merge_skeletons_two_branches_with_scale_and_anchor_alignment(self):
        import hashlib
        import numpy as np
        from pxr import Vt

        # Body stage in meters; Head stage in cm (via 0.01 scale Xform) and offset at origin.
        body_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(body_stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(body_stage, 1.0)
        b_root = UsdSkel.Root.Define(body_stage, "/Body")
        body_stage.SetDefaultPrim(b_root.GetPrim())
        b_skel = UsdSkel.Skeleton.Define(body_stage, "/Body/Skeleton")
        b_skel.CreateJointsAttr(["root", "root/neck_01", "root/neck_01/head"])
        b_skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 0.1, 0.0)),
        ])
        b_skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.5, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 1.6, 0.0)),
        ])
        b_anim = UsdSkel.Animation.Define(body_stage, "/Body/Anim")
        b_anim.CreateBlendShapesAttr(["body_breath"])
        b_anim.CreateBlendShapeWeightsAttr([0.0])
        UsdSkel.BindingAPI.Apply(b_skel.GetPrim()).CreateAnimationSourceRel().SetTargets([b_anim.GetPath()])

        head_stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(head_stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(head_stage, 1.0)
        h_root = UsdGeom.Xform.Define(head_stage, "/Head")
        h_root.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))
        head_stage.SetDefaultPrim(h_root.GetPrim())
        h_skel = UsdSkel.Skeleton.Define(head_stage, "/Head/HeadSkel")
        h_skel.CreateJointsAttr(["neck_01", "neck_01/head", "neck_01/head/eye_l"])
        # Head rig centered near origin (neck_01 at y=0 cm, head at y=10 cm, eye at y=20 cm)
        h_skel.CreateRestTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 10.0, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(3.0, 10.0, 5.0)),
        ])
        h_skel.CreateBindTransformsAttr([
            Gf.Matrix4d(1.0),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(0.0, 10.0, 0.0)),
            Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(3.0, 20.0, 5.0)),
        ])
        h_anim = UsdSkel.Animation.Define(head_stage, "/Head/HeadAnim")
        h_anim.CreateBlendShapesAttr(["jawOpen", "eyeBlinkL"])
        h_anim.CreateBlendShapeWeightsAttr([0.0, 0.0])
        UsdSkel.BindingAPI.Apply(h_skel.GetPrim()).CreateAnimationSourceRel().SetTargets([h_anim.GetPath()])

        h_mesh = UsdGeom.Mesh.Define(head_stage, "/Head/FaceMesh")
        h_mesh.CreatePointsAttr([Gf.Vec3f(3.0, 20.0, 5.0), Gf.Vec3f(4.0, 20.0, 5.0), Gf.Vec3f(3.0, 21.0, 5.0)])
        h_mesh.CreateFaceVertexCountsAttr([3])
        h_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        hb = UsdSkel.BindingAPI.Apply(h_mesh.GetPrim())
        hb.CreateSkeletonRel().SetTargets([h_skel.GetPath()])
        # Direct jointIndices (no per-mesh skel:joints): index 2 is eye_l
        hb.CreateJointIndicesPrimvar(False, 1).Set([2, 2, 2])
        hb.CreateJointWeightsPrimvar(False, 1).Set([1.0, 1.0, 1.0])

        branch = lambda edge: "/Scene/Branch_" + hashlib.sha256(edge.encode()).hexdigest()[:16]
        stage, alive = compose_character_node(
            [("body", body_stage), ("head", head_stage)],
            {
                "character": {
                    "baseSkeletonPath": branch("body") + "/Skeleton",
                    "skeletonMerges": [
                        {
                            "id": "m-pair",
                            "enabled": True,
                            "baseSkeletonPath": branch("body") + "/Skeleton",
                            "attachedSkeletonPath": branch("head") + "/HeadSkel",
                            "alignToAnchor": True,
                        }
                    ],
                }
            },
        )

        # Head mesh branch stays active (not pruned) and is rebound to body skeleton
        face_prim = stage.GetPrimAtPath(branch("head") + "/FaceMesh")
        self.assertTrue(face_prim.IsActive())
        fb = UsdSkel.BindingAPI(face_prim)
        self.assertEqual(fb.GetInheritedSkeleton().GetPath().pathString, branch("body") + "/Skeleton")
        # Direct joint index 2 (eye_l) remapped to unified index 3
        self.assertEqual(list(fb.GetJointIndicesPrimvar().Get()), [3, 3, 3])
        # Blend shape channels merged onto body animation
        merged_bs = list(UsdSkel.Animation(stage.GetPrimAtPath(branch("body") + "/Anim")).GetBlendShapesAttr().Get())
        self.assertEqual(merged_bs, ["body_breath", "jawOpen", "eyeBlinkL"])

        # Rest-pose skinned position: (3, 20, 5) cm scaled by 0.01 and aligned onto body neck_01 (0, 1.5, 0) -> (0.03, 1.70, 0.05) m
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.TraverseInstanceProxies())
        skel_q = cache.GetSkelQuery(UsdSkel.Skeleton(stage.GetPrimAtPath(branch("body") + "/Skeleton")))
        skin_q = cache.GetSkinningQuery(face_prim)
        pts = Vt.Vec3fArray(UsdGeom.Mesh(face_prim).GetPointsAttr().Get())
        skin_q.ComputeSkinnedPoints(skel_q.ComputeSkinningTransforms(Usd.TimeCode.Default()), pts)
        np.testing.assert_allclose(np.asarray(pts[0], dtype=np.float64), [0.03, 1.70, 0.05], atol=1e-4)

    def test_merge_skeletons_rejects_disjoint_skeletons(self):
        src = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(src, "/SceneRoot")
        src.SetDefaultPrim(root.GetPrim())
        s1 = UsdSkel.Skeleton.Define(src, "/SceneRoot/SkelA")
        s1.CreateJointsAttr(["pelvis", "pelvis/spine"])
        s1.CreateRestTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])
        s1.CreateBindTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])
        s2 = UsdSkel.Skeleton.Define(src, "/SceneRoot/SkelB")
        s2.CreateJointsAttr(["tentacle_0", "tentacle_0/tentacle_1"])
        s2.CreateRestTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])
        s2.CreateBindTransformsAttr([Gf.Matrix4d(1.0), Gf.Matrix4d(1.0)])

        with self.assertRaisesRegex(ValueError, "no shared joint names"):
            compose_character_node(
                [("single", src)],
                {
                    "character": {
                        "skeletonMerges": [
                            {
                                "id": "m-bad",
                                "enabled": True,
                                "baseSkeletonPath": "/SceneRoot/SkelA",
                                "attachedSkeletonPath": "/SceneRoot/SkelB",
                                "alignToAnchor": True,
                            }
                        ]
                    }
                },
            )

    def test_joint_attachment_live_grooms_tracks_downstream_pose_unmatched_gizmo_and_unattach_sync(self):
        import json
        from dataclasses import replace
        from ovstage_sync import OvstageSyncEngine, _xform_tuple
        from usd_graph import apply_live_groom_xforms, groom_xform_only_changes
        from viewport_bounds import transform_gizmo_offset

        with tempfile.TemporaryDirectory() as folder:
            source_path = os.path.join(folder, "character.usda")
            self._create_head_character(source_path)
            source = Usd.Stage.Open(source_path)
            UsdGeom.Cube.Define(source, "/CharRoot/Pendant")
            source.GetRootLayer().Save()

            base_graph = {
                "dependencies": [{"id": "asset", "kind": "usd", "path": source_path}],
                "nodes": [
                    {"id": "src", "operation": "source", "inputDependencyId": "asset"},
                    {"id": "char", "operation": "character", "character": {"jointAttachments": []}},
                ],
                "edges": [{"id": "e1", "source": "src", "target": "char"}],
                "targetNodeId": "char",
            }
            unattached_stage, _alive0, _ = compile_graph(base_graph)
            skel_path = str(next(p.GetPath() for p in unattached_stage.Traverse() if p.IsA(UsdSkel.Skeleton)))
            anim_path = str(next(p.GetPath() for p in unattached_stage.Traverse() if p.IsA(UsdSkel.Animation)))
            pendant_path = str(next(p.GetPath() for p in unattached_stage.Traverse() if p.GetName() == "Pendant"))

            # 1. Baseline sync engine on unattached stage
            sync = OvstageSyncEngine()
            sync.capture_baseline(unattached_stage, 0.0)

            # 2. Attach Pendant + an unmatched rule; add downstream Pose at poseTime=2.0
            posed_graph = {
                "dependencies": [{"id": "asset", "kind": "usd", "path": source_path}],
                "nodes": [
                    {"id": "src", "operation": "source", "inputDependencyId": "asset"},
                    {
                        "id": "char",
                        "operation": "character",
                        "character": {
                            "jointAttachments": [
                                {
                                    "id": "ja-pendant",
                                    "enabled": True,
                                    "targetQuery": "Pendant",
                                    "jointName": "head",
                                    "offsetTranslation": [0.0, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                },
                                {
                                    "id": "ja-unmatched",
                                    "enabled": True,
                                    "targetQuery": "/Scene/Branch_nonexistent/GLTF",
                                    "jointName": "head",
                                    "offsetTranslation": [0.0, 0.0, 0.0],
                                    "offsetRotation": [0.0, 0.0, 0.0],
                                    "offsetScale": [1.0, 1.0, 1.0],
                                },
                            ]
                        },
                    },
                    {
                        "id": "pose",
                        "operation": "pose",
                        "pose": {
                            "entries": [
                                {
                                    "id": "pe1",
                                    "animationPath": anim_path,
                                    "mode": "pose",
                                    "poseTime": 2.0,
                                }
                            ],
                            "mappings": [{"id": "m1", "skeletonPath": skel_path, "entryId": "pe1"}],
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "src", "target": "char"},
                    {"id": "e2", "source": "char", "target": "pose"},
                ],
                "targetNodeId": "pose",
            }
            live_grooms = {}
            posed_stage, _alive1, _ = compile_graph(posed_graph, live_grooms=live_grooms)

            # Both matched AND unmatched rules must have posed joint_world_samples matching Pendant's posed world origin, never None (pelvis fallback)
            pendant_posed_origin = UsdGeom.XformCache(0.0).GetLocalToWorldTransform(
                posed_stage.GetPrimAtPath(pendant_path)
            ).ExtractTranslation()
            off_matched = transform_gizmo_offset(
                posed_stage, posed_graph, "joint:char:ja-pendant", None, live_grooms, Gf.Vec3d(0, 0, 0)
            )
            off_unmatched = transform_gizmo_offset(
                posed_stage, posed_graph, "joint:char:ja-unmatched", None, live_grooms, Gf.Vec3d(0, 0, 0)
            )
            self.assertIsNotNone(off_matched)
            self.assertIsNotNone(off_unmatched)
            for axis in range(3):
                self.assertAlmostEqual(off_matched[axis], pendant_posed_origin[axis], places=4)
                self.assertAlmostEqual(off_unmatched[axis], pendant_posed_origin[axis], places=4)
            # Verify Pose actually shifted the joint away from rest X=0
            self.assertGreater(abs(pendant_posed_origin[0]), 0.1)

            # 3. Simulate attach -> fast live gizmo drag -> unattach via OvstageSyncEngine
            attached_only_graph = {
                **base_graph,
                "nodes": [
                    base_graph["nodes"][0],
                    posed_graph["nodes"][1],
                ],
            }
            lg_char = {}
            attached_stage, _alive2, _ = compile_graph(attached_only_graph, live_grooms=lg_char)
            diff_attach = sync.compute_diff(attached_stage, 0.0)
            sync.commit_diff(diff_attach)

            # Simulate fast gizmo drag updating Pendant in-place + updating sync.live_prims xform_sig
            dragged_graph = json.loads(json.dumps(attached_only_graph))
            dragged_graph["nodes"][1]["character"]["jointAttachments"][0]["offsetTranslation"] = [0.5, 0.25, -0.1]
            changed = groom_xform_only_changes(attached_only_graph, dragged_graph, lg_char)
            self.assertIsNotNone(changed)
            prim_updates = apply_live_groom_xforms(changed, lg_char)
            self.assertEqual(len(prim_updates), 1)
            p_prim = attached_stage.GetPrimAtPath(pendant_path)
            xf = UsdGeom.Xformable(p_prim)
            local_mat = xf.GetLocalTransformation(Usd.TimeCode(0.0))
            sync.live_prims[pendant_path] = replace(
                sync.live_prims[pendant_path],
                xform_sig=_xform_tuple(local_mat, bool(xf.GetResetXformStack())),
            )

            # Now unattach completely -> sync.compute_diff MUST detect xform reset back to unattached!
            unattached_again, _alive3, _ = compile_graph(base_graph)
            diff_unattach = sync.compute_diff(unattached_again, 0.0)
            self.assertFalse(diff_unattach.is_noop)
            changed_xform_paths = [p for p, _, _ in diff_unattach.xform_changed]
            self.assertIn(pendant_path, changed_xform_paths)


if __name__ == "__main__":
    unittest.main()
