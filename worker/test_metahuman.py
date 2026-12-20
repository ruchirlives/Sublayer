"""DNA adapter checks with real upstream USD; Epic binary fixture is opt-in."""
import hashlib
import os
import tempfile
import types
import unittest
from unittest.mock import patch

from pxr import Gf, Usd, UsdGeom, UsdSkel
from metahuman import load_dna, stage_from_reader

SDK = types.SimpleNamespace(Direction_left=0, Direction_up=2, Direction_front=4,
                            TranslationUnit_cm=0, TranslationUnit_m=1,
                            RotationUnit_degrees=0, RotationUnit_radians=1)


class Reader:
    """Child precedes its parent; split UV seam shares the position index."""
    def getLODCount(self): return 1
    def getCoordinateSystem(self): return types.SimpleNamespace(xAxis=0, yAxis=2, zAxis=4)
    def getTranslationUnit(self): return 0
    def getRotationUnit(self): return 0
    def getName(self): return 'Fixture'
    def getJointCount(self): return 2
    def getJointParentIndex(self, i): return 1
    def getJointName(self, i): return ['child', 'root'][i]
    def getNeutralJointTranslation(self, i): return [(0, 2, 0), (1, 0, 0)][i]
    def getNeutralJointRotation(self, i): return (0, 0, 90) if i == 1 else (0, 0, 0)
    def getBlendShapeChannelCount(self): return 1
    def getBlendShapeChannelName(self, i): return 'smile'
    def getMeshIndicesForLOD(self, lod): return [0]
    def getMeshCount(self): return 1
    def getMeshName(self, i): return 'head'
    def getVertexPositionCount(self, m): return 3
    def getVertexPosition(self, m, i): return [(0, 0, 0), (1, 0, 0), (0, 1, 0)][i]
    def getVertexLayoutCount(self, m): return 4
    def getVertexLayoutPositionIndices(self, m): return [0, 1, 2, 0]
    def getFaceCount(self, m): return 2
    def getFaceVertexLayoutIndices(self, m, i): return [[0, 1, 2], [3, 2, 1]][i]
    def getVertexTextureCoordinateCount(self, m): return 4
    def getVertexLayoutTextureCoordinateIndices(self, m): return [0, 1, 2, 3]
    def getVertexTextureCoordinate(self, m, i): return [(0, 0), (1, 0), (0, 1), (1, 1)][i]
    def getVertexNormalCount(self, m): return 1
    def getVertexLayoutNormalIndices(self, m): return [0] * 4
    def getVertexNormal(self, m, i): return (0, 0, 1)
    def getSkinWeightsCount(self, m): return 3
    def getSkinWeightsJointIndices(self, m, i): return [0, 1] if i == 0 else [1]
    def getSkinWeightsValues(self, m, i): return [0.25, 0.75] if i == 0 else [1.0]
    def getBlendShapeTargetCount(self, m): return 1
    def getBlendShapeChannelIndex(self, m, t): return 0
    def getBlendShapeTargetVertexIndices(self, m, t): return [2, 0]
    def getBlendShapeTargetDeltaCount(self, m, t): return 2
    def getBlendShapeTargetDelta(self, m, t, i): return [(0, 0, 2), (0, 0, 1)][i]


class MetaHumanTests(unittest.TestCase):
    def test_neutral_rig_topology_seams_weights_and_sparse_shapes(self):
        stage = stage_from_reader(Reader(), 0, SDK)
        self.assertTrue(stage.GetRootLayer().anonymous)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 0.01)
        skel = UsdSkel.Skeleton.Get(stage, '/MetaHuman/Skeleton')
        self.assertEqual(list(skel.GetJointsAttr().Get()), ['root', 'root/child'])
        self.assertTrue(UsdSkel.Topology(skel.GetJointsAttr().Get()).Validate()[0])
        self.assertLess((skel.GetBindTransformsAttr().Get()[1].ExtractTranslation() - Gf.Vec3d(-1, 0, 0)).GetLength(), 1e-6)
        mesh = UsdGeom.Mesh.Get(stage, '/MetaHuman/head_0')
        self.assertEqual(list(mesh.GetFaceVertexIndicesAttr().Get()), [0, 1, 2, 0, 2, 1])
        self.assertEqual(list(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').GetIndices()), [0, 1, 2, 3, 2, 1])
        binding = UsdSkel.BindingAPI(mesh)
        self.assertEqual(list(binding.GetJointIndicesPrimvar().Get()), [1, 0, 0, 0, 0, 0])
        self.assertEqual(list(binding.GetBlendShapesAttr().Get()), ['smile'])
        shape = UsdSkel.BlendShape.Get(stage, '/MetaHuman/head_0/BlendShape_0')
        self.assertEqual(list(shape.GetPointIndicesAttr().Get()), [0, 2])
        self.assertEqual(list(shape.GetOffsetsAttr().Get()), [Gf.Vec3f(0, 0, 1), Gf.Vec3f(0, 0, 2)])
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(skel)
        self.assertTrue(query)
        # Skinning transforms at rest are identity, including rotated parents.
        for matrix in query.ComputeSkinningTransforms(0):
            self.assertTrue(Gf.IsClose(matrix, Gf.Matrix4d(1), 1e-6))

    def test_bad_dna_data_fails_closed(self):
        cases = [('getJointParentIndex', lambda i: 99),
                 ('getJointParentIndex', lambda i: 1-i),
                 ('getSkinWeightsValues', lambda m, i: [0.2]),
                 ('getFaceVertexLayoutIndices', lambda m, i: [0, 1, 99]),
                 ('getVertexLayoutTextureCoordinateIndices', lambda m: [0]),
                 ('getBlendShapeTargetVertexIndices', lambda m, t: [0, 0]),
                 ('getVertexPosition', lambda m, i: (float('nan'), 0, 0)),
                 ('getCoordinateSystem', lambda: types.SimpleNamespace(xAxis=1, yAxis=2, zAxis=4))]
        for method, value in cases:
            with self.subTest(method=method):
                reader = Reader()
                setattr(reader, method, value)
                with self.assertRaises(ValueError): stage_from_reader(reader, 0, SDK)
        for lod in (-1, 1, True, 0.5):
            with self.assertRaises(ValueError): stage_from_reader(Reader(), lod, SDK)

    def test_graph_composition_and_file_preservation(self):
        from usd_graph import compile_graph
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'source.dna')
            with open(path, 'wb') as f: f.write(b'fixture')
            graph = {'targetNodeId':'dna', 'dependencies':[{'id':'file', 'path':path}],
                     'nodes':[{'id':'dna', 'operation':'metahuman', 'inputDependencyId':'file', 'metahumanLod':0}], 'edges':[]}
            with patch('metahuman.load_dna', side_effect=lambda *args: stage_from_reader(Reader(), 0, SDK)) as load:
                stage, *alive = compile_graph(graph, reload=True)
                self.assertTrue(stage.GetPrimAtPath('/Scene/MetaHuman/Skeleton'))
                load.assert_called_once_with(path, 0)
            with open(path, 'rb') as f: self.assertEqual(f.read(), b'fixture')

    def test_missing_reader_and_rejected_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'bad.dna')
            with open(path, 'wb') as f: f.write(b'bad')
            with patch('metahuman.importlib.import_module', side_effect=ImportError()):
                with self.assertRaisesRegex(ValueError, 'Python.*ORCHFLOW_DNA_ROOT'): load_dna(path)
            sdk = types.SimpleNamespace(FileStream=lambda *args: None, BinaryStreamReader=lambda *args: types.SimpleNamespace(read=lambda: None),
                DataLayer_All=0, Status=types.SimpleNamespace(isOk=lambda:False, get=lambda:types.SimpleNamespace(message='version mismatch')))
            sdk.FileStream.AccessMode_Read=0; sdk.FileStream.OpenMode_Binary=0
            with patch('metahuman._sdk', return_value=sdk):
                with self.assertRaisesRegex(ValueError, 'version mismatch'): load_dna(path)

    def test_head_and_body_unified_skeleton_and_graph(self):
        from metahuman import compose_dna_pair
        from usd_graph import compile_graph

        class BodyReader(Reader):
            def getName(self): return 'Body'
            def getJointCount(self): return 3
            def getJointParentIndex(self, i): return [0, 0, 1][i]
            def getJointName(self, i): return ['root', 'spine_04', 'neck_01'][i]
            def getNeutralJointTranslation(self, i): return [(0, 0, 0), (0, 140, 0), (0, 15, 0)][i]
            def getNeutralJointRotation(self, i): return (0, 0, 0)
            def getMeshName(self, i): return 'body_mesh'
            def getSkinWeightsJointIndices(self, m, i): return [1]
            def getSkinWeightsValues(self, m, i): return [1.0]
            def getBlendShapeChannelCount(self): return 0
            def getBlendShapeTargetCount(self, m): return 0

        class HeadReader(Reader):
            def getName(self): return 'Head'
            def getJointCount(self): return 3
            def getJointParentIndex(self, i): return [0, 0, 1][i]
            def getJointName(self, i): return ['spine_04', 'neck_01', 'FACIAL_C_Jaw'][i]
            # Simulate a slightly different character height (135 vs body's 140)
            def getNeutralJointTranslation(self, i): return [(0, 135, 0), (0, 15, 0), (0, 5, 3)][i]
            def getNeutralJointRotation(self, i): return (0, 0, 0)
            def getMeshName(self, i): return 'head_mesh'
            def getSkinWeightsJointIndices(self, m, i): return [2] if i == 0 else [1]
            def getSkinWeightsValues(self, m, i): return [1.0]

        body_stage = stage_from_reader(BodyReader(), 0, SDK)
        head_stage = stage_from_reader(HeadReader(), 0, SDK)
        combined = compose_dna_pair(head_stage, body_stage)

        skel = UsdSkel.Skeleton.Get(combined, '/MetaHuman/Skeleton')
        self.assertTrue(skel)
        joints = list(skel.GetJointsAttr().Get())
        self.assertEqual(joints, ['root', 'root/spine_04', 'root/spine_04/neck_01', 'root/spine_04/neck_01/FACIAL_C_Jaw'])
        self.assertTrue(UsdSkel.Topology(joints).Validate()[0])

        # Verify head mesh skin indices remapped from [2, 1, 1] -> [3, 2, 2] and geomBindTransform shifts Y by +5
        head_mesh = UsdGeom.Mesh.Get(combined, '/MetaHuman/Head/head_mesh_0')
        self.assertTrue(head_mesh)
        head_binding = UsdSkel.BindingAPI(head_mesh.GetPrim())
        self.assertEqual(list(head_binding.GetJointIndicesPrimvar().Get()), [3, 2, 2])
        gbt = head_binding.GetGeomBindTransformAttr().Get()
        self.assertAlmostEqual(gbt.ExtractTranslation()[1], 5.0, places=4)
        self.assertEqual(list(head_binding.GetBlendShapeTargetsRel().GetTargets()), [head_mesh.GetPath().AppendChild('BlendShape_0')])

        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(combined.GetDefaultPrim()), Usd.PrimDefaultPredicate)
        for matrix in cache.GetSkelQuery(skel).ComputeSkinningTransforms(0):
            self.assertTrue(Gf.IsClose(matrix, Gf.Matrix4d(1), 1e-6))

        # Verify graph compilation with both inputDependencyId and metahumanBodyDependencyId
        with tempfile.TemporaryDirectory() as tmp:
            h_path = os.path.join(tmp, 'head.dna')
            b_path = os.path.join(tmp, 'body.dna')
            open(h_path, 'wb').write(b'h')
            open(b_path, 'wb').write(b'b')
            graph = {
                'targetNodeId': 'mh',
                'dependencies': [{'id': 'h', 'path': h_path}, {'id': 'b', 'path': b_path}],
                'nodes': [{'id': 'mh', 'operation': 'metahuman', 'inputDependencyId': 'h', 'metahumanBodyDependencyId': 'b', 'metahumanLod': 0}],
                'edges': [],
            }
            def _fake_load(p, lod=0):
                return head_stage if os.path.abspath(p) == os.path.abspath(h_path) else body_stage
            with patch('metahuman.load_dna', side_effect=_fake_load):
                stage, *alive = compile_graph(graph, reload=True)
                self.assertTrue(stage.GetPrimAtPath('/Scene/MetaHuman/Skeleton').IsValid())
                self.assertTrue(stage.GetPrimAtPath('/Scene/MetaHuman/Head/head_mesh_0').IsValid())
                self.assertTrue(stage.GetPrimAtPath('/Scene/MetaHuman/Body/body_mesh_0').IsValid())

    def test_body_riglogic_rbf_and_twist_swing_evaluation(self):
        import math
        from metahuman_riglogic import BodyRigLogicSolver

        rl_sdk = types.SimpleNamespace(
            RotationUnit_degrees=0, RotationUnit_radians=1,
            RBFDistanceMethod_Euclidean=0, RBFDistanceMethod_Quaternion=1,
            RBFDistanceMethod_SwingAngle=2, RBFDistanceMethod_TwistAngle=3,
            RBFFunctionType_Gaussian=0, RBFFunctionType_Exponential=1,
            RBFFunctionType_Linear=2, RBFFunctionType_Cubic=3, RBFFunctionType_Quintic=4,
            RBFNormalizeMethod_OnlyNormalizeAboveOne=0, RBFNormalizeMethod_AlwaysNormalize=1,
            RBFSolverType_Additive=0, RBFSolverType_Interpolative=1,
            TwistAxis_X=0, TwistAxis_Y=1, TwistAxis_Z=2,
        )

        # Joint 0: upperarm_r (driver), Joint 1: clavicle_pec_r (RBF driven), Joint 2: upperarm_twist_01_r (twist driven)
        q90_z = (0.0, 0.0, math.sin(math.radians(45.0)), math.cos(math.radians(45.0)))

        class RLReader:
            def getJointCount(self): return 3
            def getJointName(self, i): return ['upperarm_r', 'clavicle_pec_r', 'upperarm_twist_01_r'][i]
            # 4 raw controls; RBF pose output control lives at extended index 4 (>= rawControlCount)
            def getRawControlCount(self): return 4
            def getRawControlName(self, i): return ['upperarm_r.qx', 'upperarm_r.qy', 'upperarm_r.qz', 'upperarm_r.qw'][i]
            def getRotationUnit(self): return 0
            def getNeutralJointTranslation(self, i): return [(0, 0, 0), (5, 10, 0), (0, 0, 0)][i]
            def getNeutralJointRotation(self, i): return (0, 0, 0)
            def getRBFSolverCount(self): return 1
            def getRBFSolverRawControlIndices(self, s): return [0, 1, 2, 3]
            def getRBFSolverPoseIndices(self, s): return [0, 1]
            def getRBFSolverRawControlValues(self, s): return [0.0, 0.0, 0.0, 1.0, *q90_z]
            def getRBFPoseScale(self, p): return 1.0
            def getRBFPoseInputControlIndices(self, p): return []
            def getRBFPoseOutputControlIndices(self, p): return [] if p == 0 else [4]
            def getRBFPoseOutputControlWeights(self, p): return [] if p == 0 else [1.0]
            def getRBFSolverRadius(self, s): return 1.5
            def getRBFSolverAutomaticRadius(self, s): return True
            def getRBFSolverWeightThreshold(self, s): return 0.001
            def getRBFSolverDistanceMethod(self, s): return 1
            def getRBFSolverFunctionType(self, s): return 0
            def getRBFSolverNormalizeMethod(self, s): return 0
            def getRBFSolverTwistAxis(self, s): return 0
            def getRBFSolverType(self, s): return 1  # Interpolative
            def getSwingCount(self): return 0
            def getTwistCount(self): return 1
            def getTwistInputControlIndices(self, t): return [0, 1, 2, 3]
            def getTwistOutputJointIndices(self, t): return [2]
            def getTwistBlendWeights(self, t): return [0.5]
            def getTwistSetupTwistAxis(self, t): return 2  # Z axis
            def getJointGroupCount(self): return 1
            def getJointGroupInputIndices(self, g): return [4]
            def getJointGroupOutputIndices(self, g): return [1 * 9 + 1]  # clavicle_pec_r ty
            def getJointGroupValues(self, g): return [3.0]
            def getJointGroupJointIndices(self, g): return [1]

        solver = BodyRigLogicSolver(RLReader(), rl_sdk)
        names = ['root/upperarm_r', 'root/clavicle_pec_r', 'root/upperarm_twist_01_r']
        # At rest pose: clavicle_pec_r stays at neutral Y=10
        rest_mats = [Gf.Matrix4d(1), Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(5, 10, 0)), Gf.Matrix4d(1)]
        rest_upd = solver.evaluate(names, rest_mats)
        self.assertAlmostEqual(rest_upd[1].ExtractTranslation()[1], 10.0, places=3)
        self.assertNotIn(0, rest_upd)  # Driver joint is never overwritten

        # At 90 deg Z rotation: clavicle_pec_r lifts by +3 (Y=13) and twist_01_r gets half twist (45 deg Z)
        posed_mats = [Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), 90.0)), rest_mats[1], Gf.Matrix4d(1)]
        posed_upd = solver.evaluate(names, posed_mats)
        self.assertAlmostEqual(posed_upd[1].ExtractTranslation()[1], 13.0, places=2)
        tw_rot = posed_upd[2].ExtractRotation()
        self.assertAlmostEqual(abs(tw_rot.GetAngle()), 45.0, places=1)

    def test_metahuman_auto_materials_discover_sibling_textures(self):
        from pxr import UsdShade
        from metahuman import apply_metahuman_materials

        stage = stage_from_reader(Reader(), 0, SDK)
        with tempfile.TemporaryDirectory() as tmp:
            dna_path = os.path.join(tmp, 'head.dna')
            tex_dir = os.path.join(tmp, 'Textures')
            os.makedirs(tex_dir)
            bc_path = os.path.join(tex_dir, 'head_basecolor.png')
            nrm_path = os.path.join(tex_dir, 'head_normal.png')
            with open(dna_path, 'wb') as f: f.write(b'dna')
            with open(bc_path, 'wb') as f: f.write(b'png')
            with open(nrm_path, 'wb') as f: f.write(b'png')

            apply_metahuman_materials(stage, [dna_path])
            mesh = stage.GetPrimAtPath('/MetaHuman/head_0')
            mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            self.assertTrue(mat and mat.GetPrim().IsValid())
            std = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('StandardSurface')))
            self.assertEqual(std.GetIdAttr().Get(), 'ND_standard_surface_surfaceshader')
            bc_img = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('MtlxBaseColor')))
            self.assertEqual(os.path.normcase(bc_img.GetInput('file').Get().path), os.path.normcase(os.path.abspath(bc_path)))
            nrm_img = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('MtlxNormalTex')))
            self.assertEqual(os.path.normcase(nrm_img.GetInput('file').Get().path), os.path.normcase(os.path.abspath(nrm_path)))

    def test_metahuman_eyelashes_rgba_alpha_extraction(self):
        import struct
        from pxr import UsdShade
        from metahuman import apply_metahuman_materials

        class LashReader(Reader):
            def getMeshName(self, i): return 'eyelashes_lod0_mesh'

        stage = stage_from_reader(LashReader(), 0, SDK)
        with tempfile.TemporaryDirectory() as tmp:
            dna_path = os.path.join(tmp, 'head.dna')
            tex_dir = os.path.join(tmp, 'Textures')
            os.makedirs(tex_dir)
            lash_path = os.path.join(tex_dir, 'eyelashes_color.png')
            with open(dna_path, 'wb') as f: f.write(b'dna')
            # Minimal valid PNG signature + IHDR with color_type=6 (RGBA)
            ihdr = struct.pack('>IIBBBBB', 2, 2, 8, 6, 0, 0, 0)
            with open(lash_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n' + struct.pack('>I', len(ihdr)) + b'IHDR' + ihdr + b'\x00\x00\x00\x00')

            apply_metahuman_materials(stage, [dna_path])
            mesh = stage.GetPrimAtPath('/MetaHuman/eyelashes_lod0_mesh_0')
            mat, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            self.assertTrue(mat and mat.GetPrim().IsValid())
            rgba = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('MtlxBaseColorRGBA')))
            self.assertEqual(rgba.GetIdAttr().Get(), 'ND_image_color4')
            ext = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('MtlxAlphaExtract')))
            self.assertEqual(ext.GetIdAttr().Get(), 'ND_extract_color4')
            self.assertEqual(ext.GetInput('index').Get(), 3)
            std = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('StandardSurface')))
            self.assertTrue(std.GetInput('opacity').HasConnectedSource())
            prev = UsdShade.Shader(stage.GetPrimAtPath(mat.GetPath().AppendChild('PreviewSurface')))
            src_api, src_name, _ = prev.GetInput('opacity').GetConnectedSource()
            self.assertEqual(src_name, 'a')
            self.assertAlmostEqual(prev.GetInput('opacityThreshold').Get(), 0.05, places=4)

    def test_metahuman_srmf_unpacking_directx_normals_tearline_and_cache(self):
        from pxr import Sdr, UsdShade
        from metahuman import apply_metahuman_materials
        from usd_graph import compile_graph

        class MultiSlotReader(Reader):
            def getMeshIndicesForLOD(self, lod): return [0, 1, 2, 3]
            def getMeshCount(self): return 4
            def getMeshName(self, i):
                return ['head_lod0_mesh', 'body_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeEdge_lod0_mesh'][i]

        stage = stage_from_reader(MultiSlotReader(), 0, SDK)
        with tempfile.TemporaryDirectory() as tmp:
            dna_path = os.path.join(tmp, 'head.dna')
            maps_dir = os.path.join(tmp, 'Maps')
            os.makedirs(maps_dir)
            with open(dna_path, 'wb') as f:
                f.write(b'dna')
            for fname in (
                'Head_Basecolor.png',
                'Head_Normal.png',
                'Head_SRMF.png',
                'Body_Basecolor.png',
                'Body_Underwear_Basecolor.png',
                'Body_Normal.png',
                'Body_SRMF.png',
                'Eyes_Color.png',
                'Eyes_Normal.png',
            ):
                with open(os.path.join(maps_dir, fname), 'wb') as f:
                    f.write(b'png')

            apply_metahuman_materials(stage, [dna_path])

            # 1. Head: SRMF unpacked (R->specular + dual-lobe coat, G->calibrated roughness, B->metalness, A->sheen) + DirectX normal Y flip + ND_normalmap_float
            head_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/MetaHuman/head_lod0_mesh_0')).ComputeBoundMaterial()
            head_mp = head_mat.GetPath()
            head_std = UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('StandardSurface')))
            self.assertTrue(head_std.GetInput('specular').HasConnectedSource())
            roughness, _, _ = head_std.GetInput('specular_roughness').GetConnectedSource()
            self.assertEqual(roughness.GetPrim().GetName(), 'MtlxSRMF_RoughnessClamp')
            coat_src, _, _ = head_std.GetInput('coat').GetConnectedSource()
            self.assertEqual(coat_src.GetPrim().GetName(), 'MtlxSRMF_Coat')
            coat_r_src, _, _ = head_std.GetInput('coat_roughness').GetConnectedSource()
            self.assertEqual(coat_r_src.GetPrim().GetName(), 'MtlxSRMF_CoatRoughness')
            self.assertTrue(head_std.GetInput('metalness').HasConnectedSource())
            self.assertTrue(head_std.GetInput('sheen').HasConnectedSource())
            self.assertEqual(UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('MtlxSRMF_Specular'))).GetInput('index').Get(), 0)
            self.assertEqual(UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('MtlxSRMF_Roughness'))).GetInput('index').Get(), 1)
            self.assertEqual(UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('MtlxSRMF_Metallic'))).GetInput('index').Get(), 2)
            self.assertEqual(UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('MtlxSRMF_Fuzz'))).GetInput('index').Get(), 3)

            head_prev = UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('PreviewSurface')))
            _, r_out, _ = head_prev.GetInput('roughness').GetConnectedSource()
            _, m_out, _ = head_prev.GetInput('metallic').GetConnectedSource()
            self.assertEqual(r_out, 'g')
            self.assertEqual(m_out, 'b')

            head_nmap = UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('MtlxNormalMap')))
            self.assertEqual(head_nmap.GetIdAttr().Get(), 'ND_normalmap_float')
            self.assertTrue(stage.GetPrimAtPath(head_mp.AppendChild('MtlxFlipNormalY_Mul')).IsValid())
            self.assertTrue(stage.GetPrimAtPath(head_mp.AppendChild('MtlxFlipNormalY_Add')).IsValid())
            head_pnorm = UsdShade.Shader(stage.GetPrimAtPath(head_mp.AppendChild('PreviewNormal')))
            self.assertEqual(head_pnorm.GetInput('scale').Get(), Gf.Vec4f(2.0, -2.0, 2.0, 1.0))

            # 2. Body: Body_Underwear_Basecolor.png must NOT hijack bare Body_Basecolor.png
            body_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/MetaHuman/body_lod0_mesh_1')).ComputeBoundMaterial()
            body_bc = UsdShade.Shader(stage.GetPrimAtPath(body_mat.GetPath().AppendChild('MtlxBaseColor')))
            self.assertTrue(body_bc.GetInput('file').Get().path.lower().endswith('body_basecolor.png'))

            # 3. Eye: OpenGL normal map must NOT flip Y
            eye_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/MetaHuman/eyeLeft_lod0_mesh_2')).ComputeBoundMaterial()
            eye_mp = eye_mat.GetPath()
            self.assertFalse(stage.GetPrimAtPath(eye_mp.AppendChild('MtlxFlipNormalY_Mul')).IsValid())
            eye_pnorm = UsdShade.Shader(stage.GetPrimAtPath(eye_mp.AppendChild('PreviewNormal')))
            self.assertEqual(eye_pnorm.GetInput('scale').Get(), Gf.Vec4f(2.0, 2.0, 2.0, 1.0))

            # 4. EyeEdge uses translucent coverage with the Unreal 5.9 fade,
            # independent of the packed skin textures.
            edge_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/MetaHuman/eyeEdge_lod0_mesh_3')).ComputeBoundMaterial()
            edge_std = UsdShade.Shader(stage.GetPrimAtPath(edge_mat.GetPath().AppendChild('StandardSurface')))
            self.assertAlmostEqual(edge_std.GetInput('metalness').Get(), 1.0)
            self.assertFalse(edge_std.GetInput('transmission'))
            opacity, _, _ = edge_std.GetInput('opacity').GetConnectedSource()
            self.assertEqual(opacity.GetPrim().GetName(), 'TearlineOpacity')
            fade = UsdShade.Shader(stage.GetPrimAtPath(edge_mat.GetPath().AppendChild('TearlineFade')))
            self.assertAlmostEqual(fade.GetInput('low').Get(), 0.2)
            self.assertAlmostEqual(fade.GetInput('high').Get(), 0.5)
            coverage = UsdShade.Shader(stage.GetPrimAtPath(edge_mat.GetPath().AppendChild('TearlineCoverage')))
            self.assertAlmostEqual(coverage.GetInput('in2').Get(), 0.015)
            fallback = UsdShade.Shader(stage.GetPrimAtPath(edge_mat.GetPath().AppendChild('PreviewSurface')))
            self.assertAlmostEqual(fallback.GetInput('opacity').Get(), 0.00975)
            self.assertAlmostEqual(fallback.GetInput('metallic').Get(), 1.0)

            # 5. Verify all emitted ND_* shader IDs resolve in OpenUSD Sdr when stdlib is available
            reg = Sdr.Registry()
            if reg.GetShaderNodeByIdentifier('ND_standard_surface_surfaceshader'):
                for prim in stage.Traverse():
                    if prim.IsA(UsdShade.Shader):
                        sid = UsdShade.Shader(prim).GetIdAttr().Get()
                        if sid and sid.startswith('ND_'):
                            self.assertIsNotNone(reg.GetShaderNodeByIdentifier(sid), f'Missing Sdr node: {sid}')

        # 6. Verify compile_graph invalidates MetaHuman cache when a new SRMF texture lands after first load
        with tempfile.TemporaryDirectory() as tmp2:
            dna2 = os.path.join(tmp2, 'head.dna')
            maps2 = os.path.join(tmp2, 'Maps')
            os.makedirs(maps2)
            with open(dna2, 'wb') as f:
                f.write(b'dna')
            graph = {
                'targetNodeId': 'mh',
                'dependencies': [{'id': 'h', 'path': dna2}],
                'nodes': [{'id': 'mh', 'operation': 'metahuman', 'inputDependencyId': 'h', 'metahumanLod': 0}],
                'edges': [],
            }
            with (
                patch('metahuman.load_dna', side_effect=lambda *args: stage_from_reader(Reader(), 0, SDK)) as load,
                patch('tempfile.tempdir', tmp2),
            ):
                st1, *_ = compile_graph(graph, reload=False)
                self.assertFalse(st1.GetPrimAtPath('/Scene/MetaHuman/_Materials/MH_head/MtlxSRMF').IsValid())
                with open(os.path.join(maps2, 'Head_SRMF.png'), 'wb') as f:
                    f.write(b'srmf')
                st2, *_ = compile_graph(graph, reload=False)
                self.assertTrue(st2.GetPrimAtPath('/Scene/MetaHuman/_Materials/MH_head/MtlxSRMF').IsValid())
                graph['nodes'][0]['metahumanMaterials'] = False
                st3, *_ = compile_graph(graph, reload=False)
                self.assertFalse(st3.GetPrimAtPath('/Scene/MetaHuman/_Materials').IsValid())
                self.assertTrue(st3.GetPrimAtPath('/Scene/MetaHuman/Skeleton').IsValid())
                load.assert_called_once_with(dna2, 0)

    @unittest.skipUnless(os.environ.get('ORCHFLOW_TEST_DNA'), 'No real Epic DNA fixture selected')
    def test_real_epic_dna_read_only(self):
        path = os.environ['ORCHFLOW_TEST_DNA']
        with open(path, 'rb') as f: before = hashlib.sha256(f.read()).digest()
        stage = load_dna(path, 0)
        self.assertTrue(UsdSkel.Skeleton.Get(stage, '/MetaHuman/Skeleton'))
        self.assertGreater(sum(p.IsA(UsdGeom.Mesh) for p in stage.Traverse()), 0)
        from usd_graph import compile_graph
        graph = {'namespaceVersion':2, 'targetNodeId':'dna',
                 'nodes':[{'id':'dna', 'operation':'metahuman', 'inputDependencyId':'file'}],
                 'edges':[], 'dependencies':[{'id':'file', 'path':path}]}
        composed, alive, stats = compile_graph(graph, reload=True)
        self.assertTrue(composed.GetPrimAtPath('/Scene/MetaHuman/Skeleton'))
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(composed), 1)
        source_point = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)).GetPointsAttr().Get()[0]
        composed_mesh = next(UsdGeom.Mesh(p) for p in composed.Traverse() if p.IsA(UsdGeom.Mesh))
        world = UsdGeom.XformCache().GetLocalToWorldTransform(composed_mesh.GetPrim()).Transform(Gf.Vec3d(source_point))
        self.assertLess((world - Gf.Vec3d(source_point) * UsdGeom.GetStageMetersPerUnit(stage)).GetLength(), 1e-5)
        with open(path, 'rb') as f: self.assertEqual(hashlib.sha256(f.read()).digest(), before)

    @unittest.skipUnless(os.environ.get('ORCHFLOW_TEST_DNA_DIR'), 'No DNA fixture directory selected')
    def test_real_dna_directory_all_lods_and_source_integrity(self):
        from pathlib import Path
        from metahuman import _sdk
        dna = _sdk()
        paths = sorted(Path(os.environ['ORCHFLOW_TEST_DNA_DIR']).rglob('*.dna'))
        self.assertTrue(paths)
        for path in paths:
            before = hashlib.sha256(path.read_bytes()).digest()
            stream = dna.FileStream(str(path), dna.FileStream.AccessMode_Read, dna.FileStream.OpenMode_Binary)
            reader = dna.BinaryStreamReader(stream, dna.DataLayer_All)
            reader.read()
            self.assertTrue(dna.Status.isOk())
            for lod in range(reader.getLODCount()):
                with self.subTest(path=str(path), lod=lod):
                    stage = stage_from_reader(reader, lod, dna)
                    skel = UsdSkel.Skeleton.Get(stage, '/MetaHuman/Skeleton')
                    self.assertTrue(UsdSkel.Topology(skel.GetJointsAttr().Get()).Validate()[0])
                    cache = UsdSkel.Cache()
                    cache.Populate(UsdSkel.Root(stage.GetDefaultPrim()), Usd.PrimDefaultPredicate)
                    for matrix in cache.GetSkelQuery(skel).ComputeSkinningTransforms(0):
                        self.assertTrue(Gf.IsClose(matrix, Gf.Matrix4d(1), 1e-4))
                    meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
                    ids = list(reader.getMeshIndicesForLOD(lod))
                    self.assertEqual(len(meshes), len(ids))
                    for mesh, i in zip(meshes, ids):
                        self.assertEqual(len(mesh.GetPointsAttr().Get()), reader.getVertexPositionCount(i))
                        self.assertEqual(len(mesh.GetFaceVertexCountsAttr().Get()), reader.getFaceCount(i))
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)
            print(f'Verified all {reader.getLODCount()} LODs: {path}', flush=True)

    def test_metahuman_orm_unpacking(self):
        from pxr import UsdShade
        from metahuman import apply_metahuman_materials

        stage = stage_from_reader(Reader(), 0, SDK)
        with tempfile.TemporaryDirectory() as tmp:
            dna_path = os.path.join(tmp, 'head.dna')
            maps_dir = os.path.join(tmp, 'Maps')
            os.makedirs(maps_dir)
            with open(dna_path, 'wb') as f:
                f.write(b'dna')
            for fname in ('Head_Basecolor.png', 'Head_ORM.png'):
                with open(os.path.join(maps_dir, fname), 'wb') as f:
                    f.write(b'png')

            apply_metahuman_materials(stage, [dna_path])
            mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/MetaHuman/head_0')).ComputeBoundMaterial()
            mp = mat.GetPath()
            std = UsdShade.Shader(stage.GetPrimAtPath(mp.AppendChild('StandardSurface')))
            r_src, _, _ = std.GetInput('specular_roughness').GetConnectedSource()
            m_src, _, _ = std.GetInput('metalness').GetConnectedSource()
            self.assertEqual(r_src.GetPrim().GetName(), 'MtlxORM_Roughness')
            self.assertEqual(m_src.GetPrim().GetName(), 'MtlxORM_Metallic')
            self.assertEqual(UsdShade.Shader(stage.GetPrimAtPath(mp.AppendChild('MtlxORM_Roughness'))).GetInput('index').Get(), 1)
            self.assertEqual(UsdShade.Shader(stage.GetPrimAtPath(mp.AppendChild('MtlxORM_Metallic'))).GetInput('index').Get(), 2)

    def test_metahuman_eyelashes_toggle_defaults_on_and_deactivates_when_off(self):
        from usd_graph import compile_graph

        class HeadAndLashReader(Reader):
            def getMeshIndicesForLOD(self, lod): return [0, 1]
            def getMeshCount(self): return 2
            def getMeshName(self, i): return ['head_lod0_mesh', 'eyelashes_lod0_mesh'][i]

        with tempfile.TemporaryDirectory() as tmp:
            dna_path = os.path.join(tmp, 'head.dna')
            with open(dna_path, 'wb') as f:
                f.write(b'dna')

            def _run(extra_node_fields):
                graph = {
                    'targetNodeId': 'mh',
                    'dependencies': [{'id': 'h', 'path': dna_path}],
                    'nodes': [{'id': 'mh', 'operation': 'metahuman', 'inputDependencyId': 'h', 'metahumanLod': 0, **extra_node_fields}],
                    'edges': [],
                }
                with (
                    patch('metahuman.load_dna', side_effect=lambda *args: stage_from_reader(HeadAndLashReader(), 0, SDK)),
                    patch('tempfile.tempdir', tmp),
                ):
                    st, *_ = compile_graph(graph, reload=False)
                    return st

            # Default (omitted): eyelashes included and active
            st_default = _run({})
            self.assertTrue(st_default.GetPrimAtPath('/Scene/MetaHuman/head_lod0_mesh_0').IsActive())
            self.assertTrue(st_default.GetPrimAtPath('/Scene/MetaHuman/eyelashes_lod0_mesh_1').IsActive())

            # Toggle off (with materials on and off): eyelashes deactivated, head stays active
            st_off = _run({'metahumanEyelashes': False, 'metahumanMaterials': True})
            self.assertTrue(st_off.GetPrimAtPath('/Scene/MetaHuman/head_lod0_mesh_0').IsActive())
            self.assertFalse(st_off.GetPrimAtPath('/Scene/MetaHuman/eyelashes_lod0_mesh_1').IsActive())

            st_off_nomat = _run({'metahumanEyelashes': False, 'metahumanMaterials': False})
            self.assertTrue(st_off_nomat.GetPrimAtPath('/Scene/MetaHuman/head_lod0_mesh_0').IsActive())
            self.assertFalse(st_off_nomat.GetPrimAtPath('/Scene/MetaHuman/eyelashes_lod0_mesh_1').IsActive())

            # Toggle back on: eyelashes active again
            st_on = _run({'metahumanEyelashes': True})
            self.assertTrue(st_on.GetPrimAtPath('/Scene/MetaHuman/eyelashes_lod0_mesh_1').IsActive())

    def test_facial_riglogic_gui_raw_psd_joints_blendshapes_and_pose_node(self):
        from metahuman_riglogic import FacialRigLogicSolver
        from pose_node import apply_pose, update_live_pose

        class FacialReader:
            def getJointCount(self): return 3
            def getJointName(self, i): return ['head', 'FACIAL_C_Jaw', 'FACIAL_L_LipCorner'][i]
            def getNeutralJointTranslation(self, i): return [(0, 160, 0), (0, -5, 2), (3, -2, 8)][i]
            def getNeutralJointRotation(self, i): return (0, 0, 0)
            def getRotationUnit(self): return SDK.RotationUnit_degrees
            def getGUIControlCount(self): return 1
            def getGUIControlName(self, i): return 'CTRL_L_mouth_smile.ty'
            def getRawControlCount(self): return 2
            def getRawControlName(self, i): return ['CTRL_expressions_mouthSmileL', 'CTRL_expressions_eyeBlinkL'][i]
            def getGUIToRawInputIndices(self): return [0]
            def getGUIToRawOutputIndices(self): return [0]
            def getGUIToRawFromValues(self): return [0.0]
            def getGUIToRawToValues(self): return [1.0]
            def getGUIToRawSlopeValues(self): return [1.0]
            def getGUIToRawCutValues(self): return [0.0]
            # PSD row index 2 = raw[0] * raw[1]
            def getPSDRowIndices(self): return [2, 2]
            def getPSDColumnIndices(self): return [0, 1]
            def getPSDValues(self): return [1.0, 1.0]
            def getJointGroupCount(self): return 1
            def getJointGroupJointIndices(self, g): return [0, 1, 2]
            def getJointGroupInputIndices(self, g): return [0, 2]
            # Drive FACIAL_C_Jaw (joint 1, ty = 1*9+1 = 10) from raw[0] by -2.0
            # Drive FACIAL_L_LipCorner (joint 2, tx = 2*9+0 = 18) from raw[0] by +1.5 and PSD[2] by +0.5
            def getJointGroupOutputIndices(self, g): return [10, 18]
            def getJointGroupValues(self, g): return [-2.0, 0.0, 1.5, 0.5]
            def getBlendShapeChannelCount(self): return 2
            def getBlendShapeChannelName(self, i): return ['smile_bs', 'smile_blink_psd_bs'][i]
            def getBlendShapeChannelInputIndices(self): return [0, 2]
            def getBlendShapeChannelOutputIndices(self): return [0, 1]

        solver = FacialRigLogicSolver(FacialReader(), SDK)
        self.assertTrue(solver.has_behavior)
        usd_joints = ['root/head', 'root/head/FACIAL_C_Jaw', 'root/head/FACIAL_L_LipCorner']

        # Direct raw controls: mouthSmileL=0.8, eyeBlinkL=0.5 -> PSD=0.4
        updates, bs = solver.evaluate(usd_joints, {
            'CTRL_expressions_mouthSmileL': 0.8,
            'CTRL_expressions_eyeBlinkL': 0.5,
        })
        # Protected anchor joint 'head' (idx 0) must never be overwritten
        self.assertNotIn(0, updates)
        self.assertIn(1, updates)
        self.assertIn(2, updates)
        # Jaw ty = -5 + (-2.0 * 0.8) = -6.6
        self.assertAlmostEqual(updates[1].ExtractTranslation()[1], -6.6, places=4)
        # LipCorner tx = 3 + (1.5 * 0.8 + 0.5 * 0.4) = 4.4
        self.assertAlmostEqual(updates[2].ExtractTranslation()[0], 4.4, places=4)
        self.assertAlmostEqual(bs['smile_bs'], 0.8, places=4)
        self.assertAlmostEqual(bs['smile_blink_psd_bs'], 0.4, places=4)

        # GUI control mapping works too
        _, bs_gui = solver.evaluate(usd_joints, {'CTRL_L_mouth_smile.ty': 0.6})
        self.assertAlmostEqual(bs_gui['smile_bs'], 0.6, places=4)

        # End-to-end Pose node apply_pose + update_live_pose with facialControls
        stage = Usd.Stage.CreateInMemory()
        sr = UsdSkel.Root.Define(stage, '/MetaHuman')
        stage.SetDefaultPrim(sr.GetPrim())
        skel = UsdSkel.Skeleton.Define(stage, '/MetaHuman/Skeleton')
        skel.CreateJointsAttr(usd_joints)
        skel.GetPrim().SetCustomDataByKey('sublayer:headDnaSource', 'fake_head.dna')
        authored_joints = [
            {'name': n, 'translation': list(t), 'rotation': [1, 0, 0, 0], 'scale': [1, 1, 1],
             'rotationOffset': [0, 0, 0], 'translationOffset': [0, 0, 0]}
            for n, t in zip(usd_joints, [(0, 160, 0), (0, -5, 2), (3, -2, 8)])
        ]
        node = {
            'id': 'pose-1',
            'pose': {
                'mappings': [{'id': 'm1', 'enabled': True, 'skeletonPath': '/MetaHuman/Skeleton', 'entryId': 'e1'}],
                'entries': [{
                    'id': 'e1', 'name': 'Face Pose', 'animationPath': '', 'mode': 'pose', 'poseTime': 0.0,
                    'joints': authored_joints, 'blendShapes': ['smile_bs', 'smile_blink_psd_bs'],
                    'blendShapeWeights': [0.0, 0.0],
                    'facialControls': {'CTRL_expressions_mouthSmileL': 0.8, 'CTRL_expressions_eyeBlinkL': 0.5},
                }],
            },
        }
        live_poses = {}
        with patch('metahuman_riglogic.get_facial_riglogic_solver', return_value=solver):
            apply_pose(stage, node, {}, [], live_poses=live_poses)
            anim_path = UsdSkel.BindingAPI(skel.GetPrim()).GetAnimationSourceRel().GetTargets()[0]
            anim = UsdSkel.Animation(stage.GetPrimAtPath(anim_path))
            self.assertAlmostEqual(anim.GetTranslationsAttr().Get()[1][1], -6.6, places=4)
            self.assertAlmostEqual(anim.GetBlendShapeWeightsAttr().Get()[0], 0.8, places=4)
            self.assertAlmostEqual(anim.GetBlendShapeWeightsAttr().Get()[1], 0.4, places=4)

            # Live-pose reset to neutral via empty facialControls dict
            node['pose']['entries'][0]['facialControls'] = {}
            self.assertTrue(update_live_pose(node, live_poses['pose-1']))
            self.assertAlmostEqual(anim.GetTranslationsAttr().Get()[1][1], -5.0, places=4)
            self.assertAlmostEqual(anim.GetBlendShapeWeightsAttr().Get()[0], 0.0, places=4)

    def test_hdri_preserves_cache_and_upstream_live_pose(self):
        from usd_graph import compile_graph
        from pose_node import update_live_pose

        with tempfile.TemporaryDirectory() as tmp:
            dna_path = os.path.join(tmp, 'head.dna')
            with open(dna_path, 'wb') as f:
                f.write(b'dna')
            authored_joints = [
                {'name': 'root', 'translation': [1, 0, 0], 'rotation': [1, 0, 0, 0], 'scale': [1, 1, 1],
                 'rotationOffset': [0, 0, 0], 'translationOffset': [0, 0, 0]},
                {'name': 'root/child', 'translation': [0, 2, 0], 'rotation': [1, 0, 0, 0], 'scale': [1, 1, 1],
                 'rotationOffset': [0, 0, 0], 'translationOffset': [0, 0, 0]},
            ]
            # 1. MetaHuman -> HDRI (cache hit on second compile)
            g_hdri = {
                'targetNodeId': 'hdri',
                'dependencies': [{'id': 'h', 'path': dna_path}],
                'nodes': [
                    {'id': 'mh', 'operation': 'metahuman', 'inputDependencyId': 'h', 'metahumanLod': 0, 'metahumanMaterials': False},
                    {'id': 'hdri', 'operation': 'hdri', 'hdri': {'enabled': True, 'intensity': 500.0}},
                ],
                'edges': [{'id': 'e1', 'source': 'mh', 'target': 'hdri'}],
            }
            with (
                patch('metahuman.load_dna', side_effect=lambda *args: stage_from_reader(Reader(), 0, SDK)),
                patch('tempfile.tempdir', tmp),
            ):
                _st1, _keep1, stats1 = compile_graph(g_hdri, reload=True)
                _st2, _keep2, stats2 = compile_graph(g_hdri, reload=False)
                self.assertTrue(stats2['nodeTimings']['hdri']['cached'])

            # 2. MetaHuman -> Pose -> HDRI: HDRI downstream of Pose stays connected to live_poses across compiles
            g_pose_hdri = {
                'targetNodeId': 'hdri',
                'dependencies': [{'id': 'h', 'path': dna_path}],
                'nodes': [
                    {'id': 'mh', 'operation': 'metahuman', 'inputDependencyId': 'h', 'metahumanLod': 0, 'metahumanMaterials': False},
                    {
                        'id': 'pose',
                        'operation': 'pose',
                        'pose': {
                            'mappings': [{'id': 'm1', 'enabled': True, 'skeletonPath': '/Scene/MetaHuman/Skeleton', 'entryId': 'p1'}],
                            'entries': [{
                                'id': 'p1', 'name': 'Pose 1', 'animationPath': '', 'mode': 'pose', 'poseTime': 0.0,
                                'joints': authored_joints, 'blendShapes': ['smile'], 'blendShapeWeights': [0.0],
                            }],
                        },
                    },
                    {'id': 'hdri', 'operation': 'hdri', 'hdri': {'enabled': True, 'intensity': 500.0}},
                ],
                'edges': [
                    {'id': 'e1', 'source': 'mh', 'target': 'pose'},
                    {'id': 'e2', 'source': 'pose', 'target': 'hdri'},
                ],
            }
            with (
                patch('metahuman.load_dna', side_effect=lambda *args: stage_from_reader(Reader(), 0, SDK)),
                patch('tempfile.tempdir', tmp),
            ):
                live_poses = {}
                st, _keep, _stats = compile_graph(g_pose_hdri, reload=False, live_poses=live_poses)
                self.assertIn('pose', live_poses)
                # Mutate pose via live_poses and verify the downstream HDRI stage immediately reflects it
                updated_pose_node = dict(g_pose_hdri['nodes'][1])
                updated_joints = [dict(j) for j in authored_joints]
                updated_joints[1]['translationOffset'] = [0.0, 5.0, 0.0]
                updated_pose_node['pose'] = {
                    **updated_pose_node['pose'],
                    'entries': [{**updated_pose_node['pose']['entries'][0], 'joints': updated_joints}],
                }
                self.assertTrue(update_live_pose(updated_pose_node, live_poses['pose']))
                skel = UsdSkel.Skeleton(st.GetPrimAtPath('/Scene/MetaHuman/Skeleton'))
                anim_path = UsdSkel.BindingAPI(skel.GetPrim()).GetAnimationSourceRel().GetTargets()[0]
                anim = UsdSkel.Animation(st.GetPrimAtPath(anim_path))
                self.assertAlmostEqual(anim.GetTranslationsAttr().Get()[1][1], 7.0, places=4)


if __name__ == '__main__': unittest.main()
