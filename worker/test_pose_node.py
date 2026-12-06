import pathlib
import tempfile
import unittest
import usd_worker
from usd_graph import compile_graph, clear_graph_caches
from test_graph import skeletal_fixture
from pxr import Usd, UsdSkel, UsdGeom


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = skeletal_fixture(self.tmp.name)
        self.external = pathlib.Path(self.tmp.name) / 'clip.usda'
        source = Usd.Stage.Open(str(self.path))
        source.GetRootLayer().Export(str(self.external))
        self.before = pathlib.Path(self.path).read_bytes(), self.external.read_bytes()
        self.graph = {'targetNodeId': 'pose', 'dependencies': [
            {'id': 'rig', 'path': str(self.path)}, {'id': 'clip', 'path': str(self.external)}],
            'nodes': [{'id': 'source', 'operation': 'source', 'inputDependencyId': 'rig'},
                      {'id': 'pose', 'operation': 'pose', 'pose': {
                          'entries': [{'id': 'a', 'name': 'Sample', 'dependencyId': 'clip',
                                       'animationPath': '/Rig/Animation', 'mode': 'pose', 'poseTime': 1}],
                          'mappings': [{'id': 'r', 'skeletonPath': '/Scene/Rig/Skeleton', 'entryId': 'a'}]}}],
            'edges': [{'id': 'edge', 'source': 'source', 'target': 'pose'}]}

    def tearDown(self):
        clear_graph_caches()
        self.tmp.cleanup()

    def query(self, skeleton_path='/Scene/Rig/Skeleton'):
        stage, alive, _ = compile_graph(self.graph)
        cache = UsdSkel.Cache()
        for prim in stage.Traverse():
            if prim.IsA(UsdSkel.Root):
                cache.Populate(UsdSkel.Root(prim), Usd.PrimDefaultPredicate)
        return stage, alive, cache.GetSkelQuery(UsdSkel.Skeleton(stage.GetPrimAtPath(skeleton_path)))

    def test_pose_clip_switch_and_upstream_restore_preserve_geometry(self):
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(0)[0][3][0], 1)
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(1)[0][3][0], 1)
        points = UsdGeom.Mesh(stage.GetPrimAtPath('/Scene/Rig/Mesh')).GetPointsAttr().Get()
        self.graph['nodes'][1]['pose']['entries'][0]['mode'] = 'clip'
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(0)[0][3][0], 0)
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(1)[0][3][0], 1)
        self.assertEqual(UsdGeom.Mesh(stage.GetPrimAtPath('/Scene/Rig/Mesh')).GetPointsAttr().Get(), points)
        self.graph['nodes'][1]['pose']['mappings'][0]['entryId'] = None
        stage, alive, query = self.query()
        self.assertEqual(str(query.GetAnimQuery().GetPrim().GetPath()), '/Scene/Rig/Animation')
        self.assertEqual(self.before, (pathlib.Path(self.path).read_bytes(), self.external.read_bytes()))

    def test_reject_incompatible_joints_and_missing_target(self):
        self.graph['nodes'][1]['pose']['mappings'][0]['skeletonPath'] = '/Missing'
        with self.assertRaisesRegex(ValueError, 'existing, editable Skeleton'):
            self.query()
        self.graph['nodes'][1]['pose']['mappings'][0]['skeletonPath'] = '/Scene/Rig/Skeleton'
        source = Usd.Stage.Open(str(self.external))
        UsdSkel.Animation(source.GetPrimAtPath('/Rig/Animation')).GetJointsAttr().Set(['wrongJoint'])
        source.GetRootLayer().Save()
        with self.assertRaisesRegex(ValueError, 'retargeting'):
            self.query()

    def test_bvh_retargets_custom_paths_scale_and_frame_timing(self):
        from pxr import Gf
        from usd_graph import inspect_stage_skeletons

        stage = Usd.Stage.Open(str(self.path))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        skeleton = UsdSkel.Skeleton(stage.GetPrimAtPath('/Rig/Skeleton'))
        names = ['body', 'body/hips', 'body/hips/upper', 'body/hips/upper/knee', 'body/hips/upper/knee/ankle']
        rest = [Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(0, y, 0)) for y in (0, 1, 0, -0.3, -0.3)]
        skeleton.GetJointsAttr().Set(names)
        skeleton.GetRestTransformsAttr().Set(rest)
        skeleton.GetBindTransformsAttr().Set(UsdSkel.ConcatJointTransforms(UsdSkel.Topology(names), rest))
        stage.GetRootLayer().Save()

        bvh = pathlib.Path(self.tmp.name) / 'walk.bvh'
        bvh.write_text(
            """HIERARCHY
ROOT mocap:Hips {
  OFFSET 0 100 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Thigh {
    OFFSET 0 0 0
    CHANNELS 3 Yrotation Zrotation Xrotation
    JOINT Shin {
      OFFSET 0 -50 0
      CHANNELS 3 Xrotation Zrotation Yrotation
      JOINT Foot {
        OFFSET 0 -50 0
        CHANNELS 3 Xrotation Yrotation Zrotation
        End Site { OFFSET 0 0 10 }
      }
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.125
50 0 0 0 0 0 0 0 0 0 0 0 0 0 0
150 10 0 0 0 0 30 0 40 0 0 0 0 0 0
""", encoding='utf-8')
        before = bvh.read_bytes(), pathlib.Path(self.path).read_bytes()
        self.graph['dependencies'].append({'id': 'walk', 'path': str(bvh)})
        self.graph['nodes'].append({'id': 'motion', 'operation': 'source', 'inputDependencyId': 'walk'})
        self.graph['edges'].append({'id': 'motion-edge', 'source': 'motion', 'target': 'pose'})
        calc = self.graph['nodes'][1].pop('pose')
        scanned = inspect_stage_skeletons({'graph': self.graph})
        motion = next(item for item in scanned['animations'] if 'bvh' in item)
        metadata = motion['bvh']
        target = next(item for item in scanned['skeletons'] if not item['bvhSource'])
        skeleton_path = target['path']
        self.assertEqual(metadata['frameCount'], 2)
        self.assertAlmostEqual(metadata['frameTime'], 0.125)
        self.graph['nodes'][1]['pose'] = calc
        calc['mappings'][0]['skeletonPath'] = skeleton_path
        entry = calc['entries'][0]
        entry.pop('dependencyId')
        entry.update(mode='clip', poseTime=0, animationPath=motion['path'],
                     bvh={'metersPerUnit': 0.01, 'upAxis': 'Y', 'forwardAxis': 'Z'})
        mapping = {'rootMotion': 'scaleToCharacter', 'horizontalScale': 2, 'verticalScale': 0.5,
                   'joints': [{'role': role, 'source': src, 'target': dst}
                              for role, src, dst in zip(
                                  ('pelvis', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot'),
                                  metadata['joints'], names[1:])]}
        calc['mappings'][0]['retarget'] = mapping
        compiled, alive, query = self.query(skeleton_path)
        start = compiled.GetStartTimeCode()
        end = start + compiled.GetTimeCodesPerSecond() * 0.125
        anim = query.GetAnimQuery().GetPrim()
        self.assertEqual(anim.GetAttribute('rotations').GetTimeSamples(), [start, end])
        initial = query.ComputeJointLocalTransforms(start)
        actual = query.ComputeJointLocalTransforms(end)
        self.assertTrue(Gf.IsClose(initial[1].ExtractTranslation(), Gf.Vec3d(0, 1, 0), 1e-6))
        self.assertTrue(Gf.IsClose(actual[1].ExtractTranslation(), Gf.Vec3d(1.2, 1.03, 0), 1e-6))
        self.assertTrue(Gf.IsClose(actual[3].ExtractTranslation(), Gf.Vec3d(0, -0.3, 0), 1e-6))
        expected = (Gf.Matrix3d(Gf.Rotation(Gf.Vec3d(1, 0, 0), 40))
                    * Gf.Matrix3d(Gf.Rotation(Gf.Vec3d(0, 1, 0), 30)))
        self.assertTrue(Gf.IsClose(actual[2].ExtractRotationMatrix(), expected, 1e-6))

        mapping['rootMotion'] = 'inPlace'
        entry.update(mode='pose', poseTime=1)
        entry['bvh']['referenceFrame'] = 1
        compiled, alive, query = self.query(skeleton_path)
        actual = query.ComputeJointLocalTransforms(0)
        self.assertTrue(Gf.IsClose(actual[1].ExtractTranslation(), Gf.Vec3d(0, 1, 0), 1e-6))
        self.assertTrue(Gf.IsClose(actual[2].ExtractRotationMatrix(), Gf.Matrix3d(1), 1e-6))
        self.assertEqual(before, (bvh.read_bytes(), pathlib.Path(self.path).read_bytes()))

    def test_bvh_rejects_truncated_motion_data(self):
        from bvh_pose import read_bvh
        bvh = pathlib.Path(self.tmp.name) / 'invalid.bvh'
        bvh.write_text('HIERARCHY ROOT Hips { OFFSET 0 0 0 CHANNELS 1 Xrotation } '
                       'MOTION Frames: 2 Frame Time: 0.03 0', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Invalid BVH number'):
            read_bvh(bvh)

    def test_upstream_animation_reference(self):
        entry = self.graph['nodes'][1]['pose']['entries'][0]
        entry.pop('dependencyId')
        entry['animationPath'] = '/Scene/Rig/Animation'
        entry['mode'] = 'clip'
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(1)[0][3][0], 1)

    def test_authored_pose_capture_edit_preserves_points_and_blend_weights(self):
        from usd_graph import inspect_stage_skeletons
        import copy
        info = inspect_stage_skeletons({'graph':self.graph, 'frame':1})['skeletons'][0]
        self.assertEqual(info['parents'], [-1])
        self.assertEqual(info['worldPoints'], [[1, 0, 0]])
        cfg = self.graph['nodes'][1]['pose']
        cfg['entries'] = [{'id':'a', 'name':'Authored', 'mode':'pose', 'poseTime':1,
                           'animationPath':'', 'joints':copy.deepcopy(info['poseJoints']),
                           'blendShapes':['Smile'], 'blendShapeWeights':[0.7]}]
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(0)[0][3][0], 1)
        weights = query.GetAnimQuery().ComputeBlendShapeWeights(0)
        self.assertAlmostEqual(weights[0], 0.7)
        points = UsdGeom.Mesh(stage.GetPrimAtPath('/Scene/Rig/Mesh')).GetPointsAttr().Get()
        joint = cfg['entries'][0]['joints'][0]
        joint['rotationOffset'] = [0, 0, 90]
        joint['translationOffset'] = [2, 0, 0]
        stage, alive, query = self.query()
        matrix = query.ComputeJointLocalTransforms(0)[0]
        self.assertAlmostEqual(matrix[3][0], 3)
        self.assertAlmostEqual(abs(matrix[0][1]), 1, places=5)
        self.assertEqual(UsdGeom.Mesh(stage.GetPrimAtPath('/Scene/Rig/Mesh')).GetPointsAttr().Get(), points)
        self.assertEqual(self.before, (pathlib.Path(self.path).read_bytes(), self.external.read_bytes()))
        cfg['entries'][0]['joints'][0]['name'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'joint order changed'):
            self.query()

    def test_external_revision_refresh_and_row_bypass(self):
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(0)[0][3][0], 1)
        external = Usd.Stage.Open(str(self.external))
        anim = UsdSkel.Animation(external.GetPrimAtPath('/Rig/Animation'))
        anim.GetTranslationsAttr().Set([(3, 0, 0)], 1)
        external.GetRootLayer().Save()
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(0)[0][3][0], 3)
        self.graph['nodes'][1]['pose']['mappings'][0]['enabled'] = False
        stage, alive, query = self.query()
        self.assertEqual(str(query.GetAnimQuery().GetPrim().GetPath()), '/Scene/Rig/Animation')

    def test_independent_skeleton_rows_and_downstream_composition(self):
        from pxr import Gf
        source = Usd.Stage.Open(str(self.path))
        head = UsdSkel.Skeleton.Define(source, '/Rig/Head')
        head.CreateJointsAttr(['root'])
        head.CreateBindTransformsAttr([Gf.Matrix4d(1)])
        head.CreateRestTransformsAttr([Gf.Matrix4d(1)])
        source.GetRootLayer().Save()
        cfg = self.graph['nodes'][1]['pose']
        cfg['entries'].append({**cfg['entries'][0], 'id': 'b', 'poseTime': 0})
        cfg['mappings'].append({'id': 'head', 'skeletonPath': '/Scene/Rig/Head', 'entryId': 'b'})
        self.graph['nodes'].append({'id': 'out', 'operation': 'transform', 'transform': {'translation': [0, 0, 0]}})
        self.graph['edges'].append({'id': 'po', 'source': 'pose', 'target': 'out'})
        self.graph['targetNodeId'] = 'out'
        stage, alive, query = self.query()
        self.assertAlmostEqual(query.ComputeJointLocalTransforms(0)[0][3][0], 1)
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root(stage.GetPrimAtPath('/Scene/Rig')), Usd.PrimDefaultPredicate)
        head_query = cache.GetSkelQuery(UsdSkel.Skeleton(stage.GetPrimAtPath('/Scene/Rig/Head')))
        self.assertAlmostEqual(head_query.ComputeJointLocalTransforms(0)[0][3][0], 0)

    def test_pose_accepts_multiple_inputs(self):
        import shutil
        from usd_graph import inspect_stage_skeletons
        second_rig = pathlib.Path(self.tmp.name) / 'rig2.usda'
        shutil.copyfile(str(self.path), str(second_rig))
        multi_graph = {
            'targetNodeId': 'pose',
            'dependencies': [
                {'id': 'rig1', 'path': str(self.path)},
                {'id': 'rig2', 'path': str(second_rig)},
                {'id': 'clip', 'path': str(self.external)},
            ],
            'nodes': [
                {'id': 'src1', 'operation': 'source', 'inputDependencyId': 'rig1'},
                {'id': 'src2', 'operation': 'source', 'inputDependencyId': 'rig2'},
                {'id': 'pose', 'operation': 'pose', 'pose': {'entries': [], 'mappings': []}},
            ],
            'edges': [
                {'id': 'e1', 'source': 'src1', 'target': 'pose'},
                {'id': 'e2', 'source': 'src2', 'target': 'pose'},
            ],
        }
        scanned = inspect_stage_skeletons({'graph': multi_graph, 'frame': 0})
        skel_paths = [s['path'] for s in scanned['skeletons']]
        self.assertEqual(len(skel_paths), 2)
        self.assertTrue(all(p.startswith('/Scene/Branch_') for p in skel_paths))

        multi_graph['nodes'][2]['pose'] = {
            'entries': [
                {'id': 'a', 'name': 'Frame1', 'dependencyId': 'clip', 'animationPath': '/Rig/Animation', 'mode': 'pose', 'poseTime': 1},
                {'id': 'b', 'name': 'Frame0', 'dependencyId': 'clip', 'animationPath': '/Rig/Animation', 'mode': 'pose', 'poseTime': 0},
            ],
            'mappings': [
                {'id': 'm1', 'skeletonPath': skel_paths[0], 'entryId': 'a'},
                {'id': 'm2', 'skeletonPath': skel_paths[1], 'entryId': 'b'},
            ],
        }
        stage, alive, _ = compile_graph(multi_graph)
        cache = UsdSkel.Cache()
        for prim in stage.Traverse():
            if prim.IsA(UsdSkel.Root):
                cache.Populate(UsdSkel.Root(prim), Usd.PrimDefaultPredicate)
        q0 = cache.GetSkelQuery(UsdSkel.Skeleton(stage.GetPrimAtPath(skel_paths[0])))
        q1 = cache.GetSkelQuery(UsdSkel.Skeleton(stage.GetPrimAtPath(skel_paths[1])))
        self.assertAlmostEqual(q0.ComputeJointLocalTransforms(0)[0][3][0], 1)
        self.assertAlmostEqual(q1.ComputeJointLocalTransforms(0)[0][3][0], 0)


if __name__ == '__main__':
    unittest.main()
