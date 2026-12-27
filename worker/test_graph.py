"""Composition, transforms and instancing using real upstream USD; no renderer needed."""
import pathlib
import tempfile
import unittest
from usd_worker import compile_graph, dispatch
from pxr import Usd, UsdGeom, UsdShade, Sdf


def graph(path):
    return {'targetNodeId':'out','dependencies':[{'id':'asset','path':str(path)}],
            'nodes':[{'id':'a','operation':'source','inputDependencyId':'asset'},
                     {'id':'b','operation':'source','inputDependencyId':'asset'},
                     {'id':'left','operation':'transform','transform':{'translation':[-3,0,0]}},
                     {'id':'right','operation':'transform','transform':{'translation':[3,0,0]}},
                     {'id':'out','operation':'output'}],
            'edges':[{'id':'al','source':'a','target':'left'},{'id':'br','source':'b','target':'right'},
                     {'id':'lo','source':'left','target':'out'},{'id':'ro','source':'right','target':'out'}]}


def skeletal_fixture(folder):
    from pxr import UsdSkel, Gf
    path=pathlib.Path(folder)/'rig.usda'
    stage=Usd.Stage.CreateNew(str(path))
    root=UsdSkel.Root.Define(stage,'/Rig')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage,'Y'); UsdGeom.SetStageMetersPerUnit(stage,1)
    skeleton=UsdSkel.Skeleton.Define(stage,'/Rig/Skeleton')
    skeleton.CreateJointsAttr(['root'])
    skeleton.CreateBindTransformsAttr([Gf.Matrix4d(1)])
    skeleton.CreateRestTransformsAttr([Gf.Matrix4d(1)])
    mesh=UsdGeom.Mesh.Define(stage,'/Rig/Mesh')
    mesh.CreatePointsAttr([(-1,0,0),(1,0,0),(0,2,0)])
    mesh.CreateFaceVertexCountsAttr([3]); mesh.CreateFaceVertexIndicesAttr([0,1,2])
    mesh.CreateSubdivisionSchemeAttr('none')
    binding=UsdSkel.BindingAPI.Apply(mesh.GetPrim())
    binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
    binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1))
    binding.CreateJointIndicesPrimvar(False,1).Set([0,0,0])
    binding.CreateJointWeightsPrimvar(False,1).Set([1,1,1])
    animation=UsdSkel.Animation.Define(stage,'/Rig/Animation')
    animation.CreateJointsAttr(['root'])
    animation.CreateTranslationsAttr().Set([(0,0,0)],0)
    animation.GetTranslationsAttr().Set([(1,0,0)],1)
    animation.CreateRotationsAttr([Gf.Quatf(1)])
    animation.CreateScalesAttr([Gf.Vec3h(1)])
    UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([animation.GetPath()])
    stage.GetRootLayer().Save()
    return path


class GraphTests(unittest.TestCase):
    def test_background_plane_composes_with_emissive_texture(self):
        import hashlib
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            image = pathlib.Path(directory) / 'plate.png'
            Image.new('RGB', (160, 90)).save(image)
            inputs = {
                'targetNodeId': 'out',
                'dependencies': [{'id': 'image', 'path': str(image)}],
                'nodes': [
                    {'id': name, 'operation': 'backgroundPlane', 'inputDependencyId': 'image',
                     'transform': {'translation': [0, 2, -5]}}
                    for name in ('left', 'right')
                ] + [{'id': 'out', 'operation': 'output'}],
                'edges': [
                    {'id': name, 'source': name, 'target': 'out'}
                    for name in ('left', 'right')
                ],
            }
            stage, *_ = compile_graph(inputs)
            branch = hashlib.sha256(b'left').hexdigest()[:16]
            mesh = UsdGeom.Mesh.Get(stage, f'/Scene/Branch_{branch}/BackgroundPlane')
            self.assertEqual(mesh.GetFaceVertexCountsAttr().Get()[0], 4)
            self.assertAlmostEqual(mesh.GetPointsAttr().Get()[2][1] * 2, 90 / 160)
            self.assertEqual(mesh.ComputeLocalToWorldTransform(0).ExtractTranslation(), (0, 2, -5))
            material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            for context, port in [('mtlx', 'emission_color'), ('', 'emissiveColor')]:
                shader, *_ = material.ComputeSurfaceSource(context)
                texture, *_ = shader.GetInput(port).GetConnectedSource()
                self.assertEqual(pathlib.Path(texture.GetInput('file').Get().path), image)
            self.assertTrue(stage.GetRootLayer().anonymous)

    def test_background_parallax_projects_from_a_fixed_reference_camera(self):
        from PIL import Image
        from pxr import Gf

        with tempfile.TemporaryDirectory() as directory:
            image = pathlib.Path(directory) / 'plate.png'
            Image.new('RGB', (160, 90)).save(image)
            inputs = {
                'targetNodeId': 'plate',
                'dependencies': [{'id': 'image', 'path': str(image)}],
                'nodes': [{
                    'id': 'plate', 'operation': 'backgroundPlane', 'inputDependencyId': 'image',
                    'transform': {'translation': [3, 0, 4]},
                    'backgroundParallax': {
                        'verticalFov': 40, 'cameraHeight': 1.6, 'groundBreak': 0.38, 'depthSpacing': 20,
                    },
                }],
                'edges': [],
            }
            stage, *_ = compile_graph(inputs)
            root = '/Scene/BackgroundPlane'
            camera = UsdGeom.Camera.Get(stage, root + '/ReferenceCamera')
            camera_to_world = camera.ComputeLocalToWorldTransform(0)
            self.assertTrue(Gf.IsClose(camera_to_world.ExtractTranslation(), Gf.Vec3d(3, 1.6, 4), 1e-6))
            to_camera = camera_to_world.GetInverse()
            x_tangent = camera.GetHorizontalApertureAttr().Get() / 100
            y_tangent = camera.GetVerticalApertureAttr().Get() / 100
            strips = []
            for name in ('Ground', 'Facade', 'Skyline'):
                mesh = UsdGeom.Mesh.Get(stage, root + '/' + name)
                points = mesh.GetPointsAttr().Get()
                strips.append(points)
                to_world = mesh.ComputeLocalToWorldTransform(0)
                uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get()
                for point, st in zip(points, uv):
                    p = to_camera.Transform(to_world.Transform(Gf.Vec3d(point)))
                    self.assertAlmostEqual(p[0] / (-p[2] * x_tangent), 2 * st[0] - 1, places=5)
                    self.assertAlmostEqual(p[1] / (-p[2] * y_tangent), 2 * st[1] - 1, places=5)
                self.assertTrue(UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0])
            ground, facade, skyline = strips
            self.assertTrue(all(abs(p[1]) < 1e-6 for p in ground))
            self.assertEqual(ground[-2:], facade[:2])
            self.assertEqual(facade[-2:], skyline[:2])
            self.assertAlmostEqual(facade[0][2] - skyline[-1][2], 20, places=4)
            self.assertTrue(stage.GetRootLayer().anonymous)

    def test_background_projection_shapes_reproject_and_use_image_alpha(self):
        import math
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            image = pathlib.Path(directory) / 'alpha.png'
            Image.new('RGBA', (160, 90), (128, 70, 20, 128)).save(image)
            plane = {
                'id': 'plate', 'operation': 'backgroundPlane', 'inputDependencyId': 'image',
                'backgroundParallax': {
                    'verticalFov': 40, 'cameraHeight': 1.6, 'groundBreak': 0.38, 'depthSpacing': 20,
                    'projectionShapes': [
                        {'id': 'box', 'name': 'Gallery', 'transform': {'translation': [-0.3, 1.6, -3], 'rotation': [0, 25, 0]}},
                        {'id': 'card', 'name': 'Screen', 'shape': 'card', 'transform': {'translation': [0.6, 1.6, -2]}},
                        {'id': 'hidden', 'name': 'Hidden', 'enabled': False, 'transform': {}},
                    ],
                },
            }
            inputs = {
                'targetNodeId': 'plate', 'dependencies': [{'id': 'image', 'path': str(image)}],
                'nodes': [plane], 'edges': [],
            }
            stage, *_ = compile_graph(inputs)
            root = '/Scene/BackgroundPlane/ProjectionShapes/Shape_'
            tangent = math.tan(math.radians(20))
            for key in ('box', 'card'):
                mesh = UsdGeom.Mesh.Get(stage, root + key)
                points = mesh.GetPointsAttr().Get()
                self.assertTrue(points)
                self.assertEqual(mesh.GetDoubleSidedAttr().Get(), key == 'card')
                uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get()
                for point, st in zip(points, uv):
                    self.assertAlmostEqual(st[0], 0.5 * (1 + point[0] / (-point[2] * tangent * 160 / 90)), places=5)
                    self.assertAlmostEqual(st[1], 0.5 * (1 + (point[1] - 1.6) / (-point[2] * tangent)), places=5)
                material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
                preview, *_ = material.ComputeSurfaceSource()
                surface, *_ = material.ComputeSurfaceSource('mtlx')
                self.assertEqual(preview.GetInput('opacity').GetConnectedSource()[1], 'a')
                self.assertTrue(surface.GetInput('opacity').HasConnectedSource())
            self.assertFalse(stage.GetPrimAtPath(root + 'hidden'))
            plane['backgroundParallax']['enabled'] = False
            stage, *_ = compile_graph(inputs)
            self.assertTrue(UsdGeom.Mesh.Get(stage, '/Scene/BackgroundPlane'))
            self.assertFalse(stage.GetPrimAtPath(root + 'card'))

    def test_extract_branch_source_follows_saved_pin_and_preserves_namespace(self):
        import json
        from usd_graph import _load_sublayer_project_graph

        with tempfile.TemporaryDirectory() as folder:
            directory = pathlib.Path(folder)
            asset = directory / 'asset.usda'
            stage = Usd.Stage.CreateNew(str(asset))
            stage.SetDefaultPrim(UsdGeom.Cube.Define(stage, '/Box').GetPrim())
            stage.GetRootLayer().Save()
            parent_path = directory / 'parent.sublayer'
            parent = {
                'nodes': [
                    {'id': 'pred', 'data': {'operation': 'source', 'inputDependencyId': 'asset'}},
                    {'id': 'move', 'data': {'operation': 'transform', 'transform': {'translation': [7, 0, 0]}}},
                    {'id': 'end', 'data': {'operation': 'output'}},
                ],
                'edges': [{'id': 'pm', 'source': 'pred', 'target': 'move'},
                          {'id': 'me', 'source': 'move', 'target': 'end'}],
                'dependencies': [{'id': 'asset', 'path': str(asset)}],
                'viewport': {'pinnedNodeId': 'pred'},
            }
            parent_path.write_text(json.dumps(parent), encoding='utf-8')
            self.assertEqual(_load_sublayer_project_graph(str(parent_path))['targetNodeId'], 'end')
            graph = {
                'targetNodeId': 'link',
                'nodes': [{'id': 'link', 'operation': 'source', 'inputDependencyId': 'parent',
                           'sourceProjectFollowPin': True}],
                'dependencies': [{'id': 'parent', 'path': str(parent_path)}],
                'edges': [],
            }
            extracted, alive, _ = compile_graph(graph)
            box = extracted.GetPrimAtPath('/Scene/Box')
            self.assertTrue(box)
            self.assertEqual(UsdGeom.XformCache().GetLocalToWorldTransform(box).ExtractTranslation()[0], 0)
            parent['viewport']['pinnedNodeId'] = 'end'
            parent_path.write_text(json.dumps(parent), encoding='utf-8')
            full, full_alive, _ = compile_graph(graph)
            self.assertEqual(UsdGeom.XformCache().GetLocalToWorldTransform(full.GetPrimAtPath('/Scene/Box')).ExtractTranslation()[0], 7)
            graph['nodes'][0]['scale'] = 1.25
            scaled, scaled_alive, _ = compile_graph(graph)
            box = scaled.GetPrimAtPath('/Scene/Box')
            self.assertTrue(box)
            self.assertAlmostEqual(UsdGeom.XformCache().GetLocalToWorldTransform(box).ExtractTranslation()[0], 8.75)

    def fixture(self, folder):
        path=pathlib.Path(folder)/'asset.usda'
        source=Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageMetersPerUnit(source,1)
        UsdGeom.SetStageUpAxis(source,UsdGeom.Tokens.y)
        root=UsdGeom.Xform.Define(source,'/Asset')
        source.SetDefaultPrim(root.GetPrim())
        UsdGeom.Cube.Define(source,'/Asset/Cube').CreateSizeAttr(2)
        source.GetRootLayer().Save()
        return path,source

    def test_transform_placement_preserves_pose_and_moves_only_filtered_geometry(self):
        from pxr import Gf
        from viewport_bounds import transform_gizmo_offset

        with tempfile.TemporaryDirectory() as folder:
            path, source = self.fixture(folder)
            cube = UsdGeom.Xformable(source.GetPrimAtPath('/Asset/Cube'))
            cube.AddTranslateOp().Set(Gf.Vec3d(4, 2, 0))
            cube.AddScaleOp().Set(Gf.Vec3f(2, 1, 1))
            other = UsdGeom.Cube.Define(source, '/Asset/Other')
            other.AddTranslateOp().Set(Gf.Vec3d(20, 0, 0))
            source.GetRootLayer().Save()
            original = path.read_bytes()
            spec = graph(path)
            spec['targetNodeId'] = 'left'
            node = spec['nodes'][2]
            node['transform'] = {'translation': [-3, 0, 0], 'rotation': [0, 0, 90], 'scale': [2, 1, 1]}
            node['transformTargets'] = [{'pattern': '/Scene/Asset/Cube', 'enabled': True},
                                        {'pattern': '/Scene/Asset/Other', 'enabled': False}]

            def pose(stage, name):
                prim = stage.GetPrimAtPath('/Scene/Asset/' + name)
                return UsdGeom.XformCache().GetLocalToWorldTransform(prim)

            before, keepalive, _ = compile_graph(spec)
            placement = dispatch({'operation': 'place_transform', 'graph': spec})
            self.assertEqual(placement['pivot'], [4, 2, 0])
            node['transform'].update(placement)
            centred, centred_layers, _ = compile_graph(spec)
            self.assertTrue(Gf.IsClose(pose(before, 'Cube'), pose(centred, 'Cube'), 1e-9))

            placement = dispatch({'operation': 'place_transform', 'graph': spec, 'point': [8, -1, 3]})
            node['transform'].update(placement)
            live = {}
            moved, moved_layers, _ = compile_graph(spec, live_transforms=live)
            self.assertTrue(Gf.IsClose(pose(moved, 'Cube').ExtractTranslation(), Gf.Vec3d(8, -1, 3), 1e-9))
            self.assertEqual(pose(moved, 'Other'), pose(before, 'Other'))
            self.assertEqual(transform_gizmo_offset(moved, spec, 'left', live, None, [1, 1, 1]), [7, -2, 2])
            self.assertEqual(path.read_bytes(), original)

            node['transformTargets'][0]['enabled'] = False
            with self.assertRaisesRegex(ValueError, 'matches no geometry'):
                dispatch({'operation': 'place_transform', 'graph': spec})

    def test_multiple_branches_share_geometry_and_original_remains_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            path,source=self.fixture(folder)
            before=path.read_bytes()
            stage,keepalive,stats=compile_graph(graph(path))
            bounds=UsdGeom.BBoxCache(0,['default']).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
            self.assertAlmostEqual(bounds.GetMin()[0],-4)
            self.assertAlmostEqual(bounds.GetMax()[0],4)
            self.assertEqual(stats['uniqueSourceAssets'],1)
            self.assertGreater(stats['instances'],0)
            self.assertGreater(stats['prototypes'],0)
            geometry=sum(1 for prototype in stage.GetPrototypes() for p in Usd.PrimRange(prototype) if p.IsA(UsdGeom.Cube))
            self.assertEqual(geometry,1,'repeated branches must share one cube prototype')
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual([p.GetName() for p in source.GetPseudoRoot().GetChildren()],['Asset'])

    def test_asset_override_branch_isolation_chaining_and_sharing(self):
        with tempfile.TemporaryDirectory() as folder:
            path, source = self.fixture(folder)
            original = str(pathlib.Path(folder)/'missing.png')
            replacement = str(pathlib.Path(folder)/'replacement.png')
            final = str(pathlib.Path(folder)/'final.png')
            shader = UsdShade.Shader.Define(source, '/Asset/Texture')
            shader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(original))
            source.GetRootLayer().Save()
            before = path.read_bytes()
            spec = graph(path)
            spec['dependencies'] += [{'id':'texture','path':replacement}, {'id':'final','path':final}]
            for node in spec['nodes'][2:4]:
                node['operation'] = 'assetOverride'
                node['assetOverrides'] = [{'originalPath':original, 'replacementDependencyId':'texture'}]
            stage, alive, _ = compile_graph(spec)
            def paths(stage):
                return [str(p.GetAttribute('inputs:file').Get().path) for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.GetAttribute('inputs:file')]
            self.assertEqual(paths(stage), [replacement, replacement])
            geometry = sum(1 for prototype in stage.GetPrototypes() for p in Usd.PrimRange(prototype) if p.IsA(UsdGeom.Cube))
            self.assertEqual(geometry, 1)
            spec['nodes'][3]['assetOverrides'] = []
            stage, alive, _ = compile_graph(spec)
            self.assertCountEqual(paths(stage), [replacement, original])
            spec['nodes'].append({'id':'chain','operation':'assetOverride','assetOverrides':[{'originalPath':original,'replacementDependencyId':'final'}]})
            spec['edges'].append({'id':'chain-edge','source':'left','target':'chain'})
            spec['targetNodeId'] = 'chain'
            stage, alive, _ = compile_graph(spec)
            self.assertEqual(paths(stage), [final])
            self.assertEqual(path.read_bytes(), before)

    def test_override_asset_arrays_samples_and_distinct_same_names(self):
        with tempfile.TemporaryDirectory() as folder:
            path, source = self.fixture(folder)
            first = str(pathlib.Path(folder)/'a'/'texture.png')
            second = str(pathlib.Path(folder)/'b'/'texture.png')
            replacement = str(pathlib.Path(folder)/'replacement.png')
            prim = source.GetPrimAtPath('/Asset')
            prim.CreateAttribute('assets', Sdf.ValueTypeNames.AssetArray).Set([Sdf.AssetPath(first), Sdf.AssetPath(second)])
            prim.CreateAttribute('optionalTexture', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath())
            prim.CreateAttribute('animated', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(first), 10)
            source.GetRootLayer().Save()
            spec = graph(path)
            spec['dependencies'].append({'id':'replacement','path':replacement})
            spec['targetNodeId'] = 'left'
            spec['nodes'][2].update(operation='assetOverride',assetOverrides=[{'originalPath':first,'replacementDependencyId':'replacement'}])
            stage, alive, _ = compile_graph(spec)
            prims = [p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.GetAttribute('assets')]
            self.assertEqual(len(prims), 1)
            self.assertEqual([pathlib.Path(a.path) for a in prims[0].GetAttribute('assets').Get()], [pathlib.Path(replacement),pathlib.Path(second)])
            self.assertEqual(prims[0].GetAttribute('animated').Get(10).path, replacement)
            self.assertEqual(prims[0].GetAttribute('optionalTexture').Get().path, '')

    def test_asset_override_inputs_discovers_arriving_usd_and_materialx_rules(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            path, source = self.fixture(folder)
            tex = pathlib.Path(folder) / 'diffuse.png'
            tex.write_bytes(b'png')
            rule_tex = pathlib.Path(folder) / 'rule_color.png'
            rule_tex.write_bytes(b'png')
            source.GetPrimAtPath('/Asset').CreateAttribute('inputs:file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex)))
            source.GetRootLayer().Save()
            spec = {
                'targetNodeId': 'override',
                'nodes': [
                    {'id': 'source', 'operation': 'source', 'inputDependencyId': 'src', 'instanced': False},
                    {
                        'id': 'mtlx',
                        'operation': 'materialx',
                        'materialXRules': [{
                            'id': 'r1',
                            'query': '*',
                            'searchType': 'simple',
                            'material': {'baseColorTextureDependencyId': 'rtex', 'useTexture': True, 'roughness': 0.5},
                        }],
                    },
                    {'id': 'override', 'operation': 'assetOverride', 'assetOverrides': []},
                ],
                'edges': [
                    {'id': 'e1', 'source': 'source', 'target': 'mtlx'},
                    {'id': 'e2', 'source': 'mtlx', 'target': 'override'},
                ],
                'dependencies': [
                    {'id': 'src', 'path': str(path)},
                    {'id': 'rtex', 'path': str(rule_tex)},
                ],
            }
            discovered = dispatch({'operation': 'asset_override_inputs', 'graph': spec})['files']
            found_paths = {os.path.normcase(os.path.realpath(entry['path'])) for entry in discovered}
            self.assertIn(os.path.normcase(os.path.realpath(str(path))), found_paths)
            self.assertIn(os.path.normcase(os.path.realpath(str(tex))), found_paths)
            self.assertIn(os.path.normcase(os.path.realpath(str(rule_tex))), found_paths)
            self.assertFalse(any(entry['path'].startswith('anon:') for entry in discovered))
            unconnected = {**spec, 'edges': []}
            self.assertEqual(dispatch({'operation': 'asset_override_inputs', 'graph': unconnected})['files'], [])

    def test_application_conversion_units_axis_scale_inverse_and_input_revision(self):
        from pxr import Gf
        with tempfile.TemporaryDirectory() as folder:
            path, source = self.fixture(folder)
            before = path.read_bytes()
            spec = graph(path)
            first_revision = None
            for axis in ['Y', 'Z']:
                for unit in [1, 0.01, 0.001]:
                    for scale in [1, 2.5]:
                        result = dispatch({'operation':'coordinate_preflight','graph':spec,'app':'Blender','upAxis':axis,'metersPerUnit':unit,'scale':scale})
                        draft = result['draft']
                        self.assertEqual(draft['factor'], scale/unit)
                        forward, inverse = Gf.Matrix4d(*[v for row in draft['forward'] for v in row]), Gf.Matrix4d(*[v for row in draft['inverse'] for v in row])
                        point = Gf.Vec3d(1, 2, 3)
                        restored = inverse.Transform(forward.Transform(point))
                        for a,b in zip(point,restored): self.assertAlmostEqual(a,b)
                        up = forward.TransformDir(Gf.Vec3d(0,1,0))
                        self.assertAlmostEqual(up[1 if axis == 'Y' else 2],scale/unit)
                        self.assertAlmostEqual(result['handoffDimensions'][0],result['inputDimensions'][0]*scale/unit)
                        self.assertEqual(result['graphStats']['uniqueSourceAssets'],1)
                        first_revision = draft['inputRevision']
            self.assertEqual(path.read_bytes(), before)
            UsdGeom.Cube(source.GetPrimAtPath('/Asset/Cube')).GetSizeAttr().Set(5)
            source.GetRootLayer().Save()
            result = dispatch({'operation':'coordinate_preflight','graph':spec,'app':'Blender','upAxis':'Z','metersPerUnit':1})
            self.assertNotEqual(result['draft']['inputRevision'],first_revision)
            for value in [0, -1, float('inf'), True]:
                with self.assertRaises(ValueError): dispatch({'operation':'coordinate_preflight','graph':spec,'upAxis':'Z','metersPerUnit':value})

    def test_handoff_export_reopens_without_anonymous_dependencies_and_preserves_instances(self):
        from usd_graph import export_handoff
        with tempfile.TemporaryDirectory() as folder:
            path, source = self.fixture(folder)
            before = path.read_bytes()
            destination = pathlib.Path(folder)/'handoff.usda'
            result = export_handoff({'graph':graph(path),'app':'Blender','upAxis':'Z','metersPerUnit':0.01,'scale':2,'destination':str(destination)})
            stage = Usd.Stage.Open(str(destination))
            self.assertEqual(UsdGeom.GetStageUpAxis(stage), 'Z')
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage),0.01)
            self.assertEqual(stage.GetDefaultPrim().GetName(),'Handoff')
            self.assertEqual(result['layerPaths'], [])
            self.assertCountEqual(stage.GetUsedLayers(), [stage.GetRootLayer(), stage.GetSessionLayer()])
            self.assertNotIn('anon:',destination.read_text())
            geometry=sum(1 for prototype in stage.GetPrototypes() for p in Usd.PrimRange(prototype) if p.IsA(UsdGeom.Cube))
            self.assertEqual(geometry,1)
            extent=UsdGeom.BBoxCache(0,['default']).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
            self.assertAlmostEqual(extent.GetSize()[0],1600)
            self.assertEqual(path.read_bytes(),before)
            request={'graph':graph(path),'app':'Blender','upAxis':'Z','metersPerUnit':1,'destination':str(destination)}
            output_before=destination.read_bytes()
            with self.assertRaisesRegex(ValueError,'already exists'): export_handoff(request)
            self.assertEqual(destination.read_bytes(),output_before)
            request['overwrite']=True
            staged=pathlib.Path(folder)/'staged-handoff.usda'
            staged_result=export_handoff({**request,'stagedDestination':str(staged)})
            self.assertEqual(destination.read_bytes(),output_before)
            self.assertEqual(staged_result['path'],str(destination))
            self.assertTrue(Usd.Stage.Open(str(staged)))
            replacement=export_handoff(request)
            self.assertNotEqual(destination.read_bytes(),output_before)
            self.assertEqual(replacement['layerPaths'], [])
            self.assertTrue(Usd.Stage.Open(str(destination)))
            request['overwrite']=False
            request['destination']=str(path)
            with self.assertRaisesRegex(ValueError,'already exists'): export_handoff(request)
            self.assertEqual(path.read_bytes(),before)

    def test_handoff_resolves_saved_patterns_against_each_upstream_revision(self):
        from usd_graph import export_handoff

        with tempfile.TemporaryDirectory() as folder:
            source = pathlib.Path(folder) / 'source.usda'
            stage = Usd.Stage.CreateNew(str(source))
            stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/Asset').GetPrim())
            for name in ('CoatA', 'Boots', 'Body'):
                UsdGeom.Cube.Define(stage, '/Asset/' + name)
            stage.GetRootLayer().Save()
            single = {
                'targetNodeId': 'source',
                'nodes': [{'id': 'source', 'operation': 'source', 'inputDependencyId': 'asset', 'instanced': False}],
                'edges': [],
                'dependencies': [{'id': 'asset', 'path': str(source)}],
            }
            rules = ['coat*', '/Scene/Asset/Boots']
            request = {'graph': single, 'upAxis': 'Y', 'metersPerUnit': 1, 'selection': rules}
            first = export_handoff({**request, 'destination': str(pathlib.Path(folder) / 'one.usda')})
            self.assertEqual(first['selectionRules'], rules)
            self.assertCountEqual(first['selection'], ['/Scene/Asset/CoatA', '/Scene/Asset/Boots'])
            UsdGeom.Cube.Define(stage, '/Asset/CoatB')
            stage.GetRootLayer().Save()
            second = export_handoff({**request, 'destination': str(pathlib.Path(folder) / 'two.usda')})
            self.assertEqual(second['selectionRules'], rules)
            self.assertIn('/Scene/Asset/CoatB', second['selection'])
            self.assertNotIn('/Scene/Asset/CoatB', first['selection'])
            with self.assertRaisesRegex(ValueError, 'matched no selectable prims'):
                export_handoff({**request, 'selection': ['Missing*'],
                                'destination': str(pathlib.Path(folder) / 'missing.usda')})

    def test_handoff_export_persists_branch_asset_overrides(self):
        from usd_graph import export_handoff
        with tempfile.TemporaryDirectory() as folder:
            path,source=self.fixture(folder)
            original=str(pathlib.Path(folder)/'missing.png')
            replacement=str(pathlib.Path(folder)/'replacement.png')
            UsdShade.Shader.Define(source,'/Asset/Shader').CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(original))
            source.GetRootLayer().Save()
            before=path.read_bytes()
            spec=graph(path)
            spec['dependencies'].append({'id':'texture','path':replacement})
            spec['nodes'][2].update(operation='assetOverride',assetOverrides=[{'originalPath':original,'replacementDependencyId':'texture'}])
            destination=pathlib.Path(folder)/'override.usda'
            export_handoff({'graph':spec,'app':'Blender','upAxis':'Y','metersPerUnit':1,'destination':str(destination)})
            stage=Usd.Stage.Open(str(destination))
            assets=[p.GetAttribute('inputs:file').Get().path for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()) if p.GetAttribute('inputs:file')]
            self.assertCountEqual([pathlib.Path(a) for a in assets],[pathlib.Path(original),pathlib.Path(replacement)])
            self.assertEqual(path.read_bytes(),before)

    def test_skeletal_branches_keep_reference_sharing_without_forced_prototypes(self):
        from pxr import UsdSkel
        from usd_graph import export_handoff
        with tempfile.TemporaryDirectory() as folder:
            path=skeletal_fixture(folder)
            before=path.read_bytes()
            stage,alive,stats=compile_graph(graph(path))
            skeletons=[p for p in stage.Traverse() if p.IsA(UsdSkel.Skeleton)]
            self.assertEqual(len(skeletons),2)
            self.assertTrue(all(not p.IsInPrototype() for p in skeletons))
            self.assertEqual(stats['uniqueSourceAssets'],1)
            for root in [p for p in stage.Traverse() if p.IsA(UsdSkel.Root)]:
                cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(root),Usd.PrimDefaultPredicate)
                skel=next(p for p in Usd.PrimRange(root) if p.IsA(UsdSkel.Skeleton))
                query=cache.GetSkelQuery(UsdSkel.Skeleton(skel))
                self.assertAlmostEqual(query.ComputeSkinningTransforms(1)[0].ExtractTranslation()[0],1)
            destination=pathlib.Path(folder)/'handoff.usda'
            export_handoff({'graph':graph(path),'app':'Blender','upAxis':'Z','metersPerUnit':1,'destination':str(destination)})
            reopened=Usd.Stage.Open(str(destination))
            self.assertEqual(sum(p.IsA(UsdSkel.Skeleton) for p in reopened.Traverse()),2)
            self.assertEqual(path.read_bytes(),before)

    def test_handoff_preserves_time_range_and_seconds_across_source_rates(self):
        from usd_graph import export_handoff
        with tempfile.TemporaryDirectory() as folder:
            path,stage=self.fixture(folder)
            stage.SetTimeCodesPerSecond(30);stage.SetFramesPerSecond(30);stage.SetStartTimeCode(30);stage.SetEndTimeCode(90)
            cube=UsdGeom.Cube(stage.GetPrimAtPath('/Asset/Cube'));cube.GetSizeAttr().Set(1,30);cube.GetSizeAttr().Set(3,90);stage.GetRootLayer().Save()
            output=pathlib.Path(folder)/'handoff.usda'
            spec=graph(path);spec['targetNodeId']='left'
            export_handoff({'graph':spec,'app':'Blender','upAxis':'Z','metersPerUnit':1,'destination':str(output)})
            handoff=Usd.Stage.Open(str(output))
            self.assertEqual((handoff.GetStartTimeCode(),handoff.GetEndTimeCode(),handoff.GetTimeCodesPerSecond()),(24,72,24))
            geometry=next(p for p in handoff.Traverse(Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Cube))
            self.assertEqual(geometry.GetAttribute('size').Get(24),1);self.assertEqual(geometry.GetAttribute('size').Get(72),3)

    def test_rotation_scale_translation_are_usd_xform_ops(self):
        with tempfile.TemporaryDirectory() as folder:
            path,_=self.fixture(folder)
            spec=graph(path);spec['targetNodeId']='left'
            spec['nodes'][2]['transform']={'translation':[5,0,0],'rotation':[0,0,90],'scale':[2,1,1]}
            stage,keepalive,_=compile_graph(spec)
            bounds=UsdGeom.BBoxCache(0,['default']).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
            self.assertAlmostEqual(bounds.GetMin()[0],4)
            self.assertAlmostEqual(bounds.GetMax()[0],6)
            self.assertAlmostEqual(bounds.GetMin()[1],-2)
            self.assertAlmostEqual(bounds.GetMax()[1],2)
            self.assertEqual(list(UsdGeom.Xformable(stage.GetDefaultPrim()).GetXformOpOrderAttr().Get()),['xformOp:translate','xformOp:rotateXYZ','xformOp:scale'])

    def test_large_mesh_is_shared_across_branches_not_authored_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            path,source=self.fixture(folder)
            mesh=UsdGeom.Mesh.Define(source,'/Asset/LargeMesh')
            mesh.CreatePointsAttr([(float(i%100)/1000,float(i//100)/1000,0) for i in range(20000)])
            mesh.CreateFaceVertexCountsAttr([3]*19998)
            mesh.CreateFaceVertexIndicesAttr([index for i in range(19998) for index in (i,i+1,i+2)])
            source.GetRootLayer().Save()
            stage,keepalive,stats=compile_graph(graph(path))
            meshes=[UsdGeom.Mesh(p) for prototype in stage.GetPrototypes() for p in Usd.PrimRange(prototype) if p.IsA(UsdGeom.Mesh)]
            self.assertEqual(len(meshes),1)
            self.assertEqual(len(meshes[0].GetPointsAttr().Get()),20000)
            self.assertEqual(stats['uniqueSourceAssets'],1)

    def test_different_units_and_up_axis_are_composed_in_meters_y_up(self):
        with tempfile.TemporaryDirectory() as folder:
            path,source=self.fixture(folder)
            UsdGeom.SetStageMetersPerUnit(source,0.01)
            UsdGeom.SetStageUpAxis(source,UsdGeom.Tokens.z)
            UsdGeom.XformCommonAPI(source.GetDefaultPrim()).SetTranslate((0,0,100))
            source.GetRootLayer().Save()
            spec=graph(path);spec['targetNodeId']='a'
            stage,keepalive,_=compile_graph(spec)
            bounds=UsdGeom.BBoxCache(0,['default']).ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
            self.assertAlmostEqual(bounds.GetMidpoint()[1],1)
            self.assertAlmostEqual(UsdGeom.GetStageMetersPerUnit(stage),1)
            self.assertEqual(UsdGeom.GetStageUpAxis(stage),'Y')

    def test_material_bind_library_materials_are_defined_and_traversable(self):
        import hashlib
        from pxr import UsdSkel
        from usd_graph import compose_material_binding_node
        geometry = Usd.Stage.CreateInMemory()
        root = UsdSkel.Root.Define(geometry, '/Scene')
        geometry.SetDefaultPrim(root.GetPrim())
        UsdGeom.Mesh.Define(geometry, '/Scene/Eye')
        library = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(library, '/Scene')
        library.SetDefaultPrim(root.GetPrim())
        material = UsdShade.Material.Define(library, '/Scene/Looks/Eye')
        shader = UsdShade.Shader.Define(library, material.GetPath().AppendChild('Shader'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        material.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'surface')
        shader.CreateInput('IoR', Sdf.ValueTypeNames.Float).Set(1.336)
        edge = 'eye_library_materials'
        target = '/Materials/MatLib_' + hashlib.sha256(edge.encode()).hexdigest()[:8] + '/Looks/Eye'
        stage, keepalive = compose_material_binding_node([('geometry', geometry), (edge, library)], {
            'materialBindings': [{'id': 'eye', 'targetQuery': '^/Scene/Eye$', 'materialPath': target, 'shaderInputs': {'IoR': 1.2, 'PathTracingQualitySwitch': True}}]
        })
        self.assertTrue(stage.GetDefaultPrim().IsA(UsdSkel.Root))
        bound, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/Eye')).ComputeBoundMaterial()
        self.assertEqual(str(bound.GetPath()), target)
        self.assertIn(target, {str(prim.GetPath()) for prim in stage.Traverse()})
        self.assertIn(target + '/Shader', {str(prim.GetPath()) for prim in stage.Traverse()})
        self.assertAlmostEqual(UsdShade.Shader(stage.GetPrimAtPath(target + '/Shader')).GetInput('IoR').Get(), 1.2)
        self.assertTrue(UsdShade.Shader(stage.GetPrimAtPath(target + '/Shader')).GetInput('PathTracingQualitySwitch').Get())
        self.assertAlmostEqual(shader.GetInput('IoR').Get(), 1.336)
        self.assertEqual([str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)], ['/Scene/Eye'])

    def test_multi_root_material_bindings_survive_namespacing(self):
        with tempfile.TemporaryDirectory() as folder:
            path=pathlib.Path(folder)/'multiple.usda'
            source=Usd.Stage.CreateNew(str(path));UsdGeom.SetStageMetersPerUnit(source,1)
            cube=UsdGeom.Cube.Define(source,'/Geometry/Cube')
            material=UsdShade.Material.Define(source,'/Looks/Material')
            shader=UsdShade.Shader.Define(source,'/Looks/Material/Shader');shader.CreateIdAttr('UsdPreviewSurface')
            material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface',Sdf.ValueTypeNames.Token))
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
            source.GetRootLayer().Save();before=path.read_bytes()
            stage,keepalive,_=compile_graph(graph(path))
            cubes=[p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Cube)]
            self.assertEqual(len(cubes),2)
            for p in cubes:
                bound,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                self.assertTrue(bound,'sibling material references must remain bound')
            self.assertEqual(path.read_bytes(),before)

    def test_reject_cycle_dangling_edges_empty_inputs_and_invalid_transform(self):
        with tempfile.TemporaryDirectory() as folder:
            path,_=self.fixture(folder)
            spec=graph(path);spec['edges'].append({'id':'cycle','source':'out','target':'a'})
            with self.assertRaisesRegex(ValueError,'cycle'):compile_graph(spec)
            spec=graph(path);spec['edges'][0]['source']='missing'
            with self.assertRaisesRegex(ValueError,'Dangling'):compile_graph(spec)
            spec=graph(path);spec['edges']=[]
            with self.assertRaisesRegex(ValueError,'needs'):compile_graph(spec)
            spec=graph(path);spec['nodes'][2]['transform']={'scale':[1,float('nan'),1]}
            with self.assertRaisesRegex(ValueError,'Invalid'):compile_graph(spec)

class SourceReplacementTests(unittest.TestCase):
    def test_replacement_preserves_placement_and_donor_material(self):
        from pxr import Gf

        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'asset.usda'
            original = Usd.Stage.CreateNew(str(path))
            original.SetDefaultPrim(UsdGeom.Xform.Define(original, '/Asset').GetPrim())
            UsdGeom.SetStageMetersPerUnit(original, 1)
            donor = UsdGeom.Sphere.Define(original, '/Asset/Donor')
            donor.AddTranslateOp().Set(Gf.Vec3d(50, 0, 0))
            material = UsdShade.Material.Define(original, '/Asset/Look')
            UsdShade.MaterialBindingAPI.Apply(donor.GetPrim()).Bind(material)
            for name in ('OldA', 'OldB'):
                cube = UsdGeom.Cube.Define(original, '/Asset/' + name)
                cube.AddTranslateOp().Set(Gf.Vec3d(3, 0, 0))
                UsdGeom.Sphere.Define(original, '/Asset/' + name + '/Obsolete')
            original.GetRootLayer().Save()
            before = path.read_bytes()
            rule = {'id': 'row', 'source': {'mode': 'prim', 'value': '/Scene/Asset/Donor'},
                    'target': {'mode': 'pattern', 'value': 'Old*'}}
            graph = {'targetNodeId': 'src', 'dependencies': [{'id': 'asset', 'path': str(path)}],
                     'nodes': [{'id': 'src', 'operation': 'source', 'inputDependencyId': 'asset',
                                'instanced': True, 'sourceReplacements': [rule]}], 'edges': []}
            stage, alive, _ = compile_graph(graph)
            for name in ('OldA', 'OldB'):
                root = '/Scene/Asset/' + name
                replacement = UsdGeom.Sphere.Get(stage, root + '/Replacement')
                self.assertTrue(replacement)
                self.assertEqual(replacement.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation(), Gf.Vec3d(3, 0, 0))
                self.assertEqual(str(UsdShade.MaterialBindingAPI(replacement.GetPrim()).ComputeBoundMaterial()[0].GetPath()), '/Scene/Asset/Look')
                self.assertFalse(stage.GetPrimAtPath(root + '/Obsolete').IsActive())
            self.assertTrue(stage.GetPrimAtPath('/Scene/Asset/Donor').IsA(UsdGeom.Sphere))
            self.assertTrue(original.GetPrimAtPath('/Asset/OldA').IsA(UsdGeom.Cube))
            self.assertEqual(path.read_bytes(), before)
            graph['nodes'][0]['sourceReplacements'].append({**rule, 'id': 'duplicate'})
            with self.assertRaisesRegex(ValueError, 'Target already has a replacement'):
                compile_graph(graph)

    def test_patterns_on_both_sides_pair_by_name(self):
        from source_replacements import replace_source_prims

        base = Usd.Stage.CreateInMemory()
        base.SetDefaultPrim(UsdGeom.Xform.Define(base, '/Scene').GetPrim())
        for branch in ('Library', 'Targets'):
            UsdGeom.Xform.Define(base, '/Scene/' + branch)
        UsdGeom.Sphere.Define(base, '/Scene/Library/A')
        UsdGeom.Capsule.Define(base, '/Scene/Library/B')
        UsdGeom.Cube.Define(base, '/Scene/Targets/B')
        UsdGeom.Cube.Define(base, '/Scene/Targets/A')
        rule = {'id': 'row', 'source': {'mode': 'pattern', 'value': '/Scene/Library/*'},
                'target': {'mode': 'pattern', 'value': '/Scene/Targets/*'}}
        result, alive = replace_source_prims(base, [rule])
        self.assertTrue(result.GetPrimAtPath('/Scene/Targets/A/Replacement').IsA(UsdGeom.Sphere))
        self.assertTrue(result.GetPrimAtPath('/Scene/Targets/B/Replacement').IsA(UsdGeom.Capsule))
        UsdGeom.Cube.Define(base, '/Scene/Targets/C')
        with self.assertRaisesRegex(ValueError, 'unique prim name'):
            replace_source_prims(base, [rule])

    def test_replacement_preserves_source_units_and_rebases_skeleton_binding(self):
        from pxr import Gf, UsdSkel
        from source_replacements import replace_source_prims

        base = Usd.Stage.CreateInMemory()
        base.SetDefaultPrim(UsdGeom.Xform.Define(base, '/Scene').GetPrim())
        donor_branch = UsdGeom.Xform.Define(base, '/Scene/Donor')
        donor_branch.AddTransformOp(opSuffix='sourceUnits').Set(Gf.Matrix4d().SetScale(0.01))
        UsdSkel.Root.Define(base, '/Scene/Donor/Human')
        skel = UsdSkel.Skeleton.Define(base, '/Scene/Donor/Human/Skeleton')
        mesh = UsdGeom.Mesh.Define(base, '/Scene/Donor/Human/Body')
        UsdSkel.BindingAPI.Apply(mesh.GetPrim()).CreateSkeletonRel().SetTargets([skel.GetPath()])
        UsdGeom.Xform.Define(base, '/Scene/Target').AddTranslateOp().Set(Gf.Vec3d(3, 0, 0))
        rule = {'id': 'row', 'source': {'mode': 'prim', 'value': '/Scene/Donor/Human'},
                'target': {'mode': 'prim', 'value': '/Scene/Target'}}
        result, alive = replace_source_prims(base, [rule])
        replacement = UsdSkel.Root.Get(result, '/Scene/Target/Replacement')
        world = replacement.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.assertAlmostEqual(world.ExtractRotationMatrix().GetRow(0).GetLength(), 0.01)
        self.assertEqual(world.ExtractTranslation(), Gf.Vec3d(3, 0, 0))
        binding = UsdSkel.BindingAPI(result.GetPrimAtPath('/Scene/Target/Replacement/Body'))
        self.assertEqual(binding.GetSkeletonRel().GetTargets(), [Sdf.Path('/Scene/Target/Replacement/Skeleton')])

    def test_source_pass_through_omits_connected_geometry_but_keeps_replacement_material(self):
        import hashlib

        with tempfile.TemporaryDirectory() as folder:
            linked_path = pathlib.Path(folder) / 'linked.usda'
            linked = Usd.Stage.CreateNew(str(linked_path))
            linked.SetDefaultPrim(UsdGeom.Xform.Define(linked, '/Shot').GetPrim())
            UsdGeom.Cube.Define(linked, '/Shot/Original')
            linked.GetRootLayer().Save()

            donor_path = pathlib.Path(folder) / 'donor.usda'
            donor = Usd.Stage.CreateNew(str(donor_path))
            donor.SetDefaultPrim(UsdGeom.Xform.Define(donor, '/Library').GetPrim())
            mesh = UsdGeom.Sphere.Define(donor, '/Library/Prop')
            UsdGeom.Cube.Define(donor, '/Library/Other')
            material = UsdShade.Material.Define(donor, '/Library/Look')
            shader = UsdShade.Shader.Define(donor, '/Library/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            donor.GetRootLayer().Save()

            def branch(edge):
                return '/Scene/Branch_' + hashlib.sha256(edge.encode()).hexdigest()[:16]

            target_path = branch('own-source') + '/Shot/Original'
            library_path = branch('connected') + '/Library'
            source = {'id': 'source', 'operation': 'source', 'inputDependencyId': 'linked', 'instanced': True,
                      'sourceReplacements': [{'id': 'swap', 'source': {'mode': 'prim', 'value': library_path + '/Prop'},
                                             'target': {'mode': 'prim', 'value': target_path}}]}
            graph = {'targetNodeId': 'source', 'nodes': [source, {'id': 'donor', 'operation': 'source', 'inputDependencyId': 'donor'}],
                     'edges': [{'id': 'connected', 'source': 'donor', 'target': 'source'}],
                     'dependencies': [{'id': 'linked', 'path': str(linked_path)}, {'id': 'donor', 'path': str(donor_path)}]}
            combined, combined_alive, _ = compile_graph(graph)
            self.assertTrue(combined.GetPrimAtPath(library_path + '/Prop').IsActive())
            source['sourcePassThrough'] = False
            output, alive, _ = compile_graph(graph)
            self.assertFalse(output.GetPrimAtPath(library_path + '/Prop').IsActive())
            self.assertFalse(output.GetPrimAtPath(library_path + '/Other').IsActive())
            replacement = output.GetPrimAtPath(target_path + '/Replacement')
            self.assertTrue(replacement.IsA(UsdGeom.Sphere))
            bound, _ = UsdShade.MaterialBindingAPI(replacement).ComputeBoundMaterial()
            self.assertEqual(str(bound.GetPath()), library_path + '/Look')
            self.assertEqual(str(bound.GetSurfaceOutput().GetConnectedSource()[0].GetPrim().GetPath()), library_path + '/Shader')
            self.assertTrue(donor.GetPrimAtPath('/Library/Prop').IsActive())

            source.pop('sourceReplacements')
            source.pop('inputDependencyId')
            empty, empty_alive, _ = compile_graph(graph)
            self.assertTrue(empty.GetDefaultPrim())
            self.assertEqual(empty.GetDefaultPrim().GetChildren(), [])


class DeleteNodeTests(unittest.TestCase):
    def test_delete_accepts_material_bind_style_queries(self):
        from usd_graph import apply_delete

        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim('/Scene')
        stage.SetDefaultPrim(root)
        targets = ('TasselLeft', 'TrimFront', 'Button', 'Exact', 'ExactCopy', 'Keep')
        for target in targets:
            UsdGeom.Cube.Define(stage, '/Scene/' + target)

        with self.assertRaisesRegex(ValueError, 'Delete row 2 regex'):
            apply_delete(stage, ['Exact', '^('])
        self.assertTrue(stage.GetPrimAtPath('/Scene/Exact').IsActive())

        apply_delete(stage, ['tassel', '/Scene/Trim*', '^/Scene/Button$', '/Scene/Exact', 'missing'])
        for target in targets[:4]:
            self.assertFalse(stage.GetPrimAtPath('/Scene/' + target).IsActive())
        for target in targets[4:]:
            self.assertTrue(stage.GetPrimAtPath('/Scene/' + target).IsActive())

        apply_delete(stage, ['*'])
        self.assertTrue(root.IsActive())
        self.assertFalse(stage.GetPrimAtPath('/Scene/Keep').IsActive())

    def test_delete_is_branch_local_and_does_not_change_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path=pathlib.Path(folder)/'source.usda'
            source=Usd.Stage.CreateNew(str(path));root=UsdGeom.Xform.Define(source,'/World');source.SetDefaultPrim(root.GetPrim());UsdGeom.Cube.Define(source,'/World/A');UsdGeom.Cube.Define(source,'/World/B');source.GetRootLayer().Save();before=path.read_bytes()
            from usd_graph import apply_delete
            layer=Sdf.Layer.CreateAnonymous();layer.subLayerPaths=[str(path)];stage=Usd.Stage.Open(layer)
            apply_delete(stage,['/World/A']);self.assertFalse(stage.GetPrimAtPath('/World/A').IsActive());self.assertTrue(stage.GetPrimAtPath('/World/B').IsActive());self.assertTrue(source.GetPrimAtPath('/World/A').IsActive());self.assertEqual(path.read_bytes(),before)
            with self.assertRaises(ValueError):apply_delete(stage,['/World/Missing'])
            with self.assertRaises(ValueError):apply_delete(stage,['/'])


class RestructureNodeTests(unittest.TestCase):
    def test_restructure_moves_prims_into_target_container_single_and_multi_input(self):
        with tempfile.TemporaryDirectory() as folder:
            p1 = pathlib.Path(folder) / 'mega.usda'
            s1 = Usd.Stage.CreateNew(str(p1))
            r1 = UsdGeom.Xform.Define(s1, '/Mega_Rock_01')
            UsdGeom.Mesh.Define(s1, '/Mega_Rock_01/Mesh')
            s1.SetDefaultPrim(r1.GetPrim())
            s1.GetRootLayer().Save()

            p2 = pathlib.Path(folder) / 'other.usda'
            s2 = Usd.Stage.CreateNew(str(p2))
            r2 = UsdGeom.Xform.Define(s2, '/Other_Tree')
            UsdGeom.Mesh.Define(s2, '/Other_Tree/Mesh')
            s2.SetDefaultPrim(r2.GetPrim())
            s2.GetRootLayer().Save()

            rule = {'sourceQuery': 'Mega', 'targetParent': '/Scene/Megascans', 'containerType': 'Scope', 'enabled': True}

            g1 = {
                'targetNodeId': 'rest',
                'dependencies': [{'id': 'd1', 'path': str(p1)}],
                'nodes': [
                    {'id': 's1', 'operation': 'source', 'inputDependencyId': 'd1'},
                    {'id': 'rest', 'operation': 'restructure', 'restructureRules': [rule]},
                ],
                'edges': [{'id': 'e1', 'source': 's1', 'target': 'rest'}],
            }
            st1, *_ = compile_graph(g1)
            prims1 = [str(p.GetPath()) for p in st1.Traverse(Usd.TraverseInstanceProxies())]
            self.assertIn('/Scene/Megascans/Mega_Rock_01', prims1)
            self.assertIn('/Scene/Megascans/Mega_Rock_01/Mesh', prims1)
            self.assertNotIn('/Scene/Mega_Rock_01', prims1)

            g2 = {
                'targetNodeId': 'rest',
                'dependencies': [{'id': 'd1', 'path': str(p1)}, {'id': 'd2', 'path': str(p2)}],
                'nodes': [
                    {'id': 's1', 'operation': 'source', 'inputDependencyId': 'd1'},
                    {'id': 's2', 'operation': 'source', 'inputDependencyId': 'd2'},
                    {'id': 'rest', 'operation': 'restructure', 'restructureRules': [rule]},
                ],
                'edges': [
                    {'id': 'e1', 'source': 's1', 'target': 'rest'},
                    {'id': 'e2', 'source': 's2', 'target': 'rest'},
                ],
            }
            st2, *_ = compile_graph(g2)
            prims2 = [str(p.GetPath()) for p in st2.Traverse(Usd.TraverseInstanceProxies())]
            self.assertIn('/Scene/Megascans/Mega_Rock_01', prims2)
            self.assertIn('/Scene/Megascans/Mega_Rock_01/Mesh', prims2)
            self.assertFalse(any(p.endswith('/Mega_Rock_01') and not p.startswith('/Scene/Megascans/') for p in prims2))
            self.assertTrue(any(p.endswith('/Other_Tree/Mesh') for p in prims2))

    def test_restructure_preserves_parent_world_transform(self):
        from pxr import Gf
        with tempfile.TemporaryDirectory() as folder:
            p1 = pathlib.Path(folder) / 'mega.usda'
            s1 = Usd.Stage.CreateNew(str(p1))
            r1 = UsdGeom.Xform.Define(s1, '/Mega_Rock_01')
            r1.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
            UsdGeom.Cube.Define(s1, '/Mega_Rock_01/Mesh')
            s1.SetDefaultPrim(r1.GetPrim())
            s1.GetRootLayer().Save()

            g = {
                'targetNodeId': 'rest',
                'dependencies': [{'id': 'd1', 'path': str(p1)}],
                'nodes': [
                    {'id': 's1', 'operation': 'source', 'inputDependencyId': 'd1'},
                    {'id': 'xform', 'operation': 'transform', 'transform': {'translation': [100, 20, 30], 'rotation': [0, 90, 0]}},
                    {'id': 'rest', 'operation': 'restructure', 'restructureRules': [
                        {'sourceQuery': 'Mega_Rock_01', 'targetParent': '/Scene/Megascans', 'containerType': 'Scope', 'enabled': True}
                    ]},
                ],
                'edges': [
                    {'id': 'e1', 'source': 's1', 'target': 'xform'},
                    {'id': 'e2', 'source': 'xform', 'target': 'rest'},
                ],
            }
            st_before, *_ = compile_graph(dict(g, targetNodeId='xform'))
            st_after, *_ = compile_graph(g)
            mesh_before = [p for p in st_before.Traverse(Usd.TraverseInstanceProxies()) if p.GetName() == 'Mesh'][0]
            mesh_after = [p for p in st_after.Traverse(Usd.TraverseInstanceProxies()) if p.GetName() == 'Mesh'][0]
            self.assertEqual(str(mesh_after.GetPath()), '/Scene/Megascans/Mega_Rock_01/Mesh')
            w_before = UsdGeom.XformCache().GetLocalToWorldTransform(mesh_before).ExtractTranslation()
            w_after = UsdGeom.XformCache().GetLocalToWorldTransform(mesh_after).ExtractTranslation()
            self.assertTrue(Gf.IsClose(w_before, w_after, 1e-6))

    def test_restructure_preserves_external_and_moved_material_bindings(self):
        from usd_graph import apply_restructure
        up = Usd.Stage.CreateInMemory()
        scene = UsdGeom.Xform.Define(up, '/Scene')
        up.SetDefaultPrim(scene.GetPrim())
        mat1 = UsdShade.Material.Define(up, '/Scene/Materials/RockMat')
        mat2 = UsdShade.Material.Define(up, '/Scene/Materials/Mega_Mat')
        UsdGeom.Xform.Define(up, '/Scene/Mega_Rock')
        mesh1 = UsdGeom.Cube.Define(up, '/Scene/Mega_Rock/Mesh1')
        mesh2 = UsdGeom.Cube.Define(up, '/Scene/Mega_Rock/Mesh2')
        UsdShade.MaterialBindingAPI.Apply(mesh1.GetPrim()).Bind(mat1)
        UsdShade.MaterialBindingAPI.Apply(mesh2.GetPrim()).Bind(mat2)

        overlay = Sdf.Layer.CreateAnonymous('restructure.usda')
        overlay.subLayerPaths = [up.GetRootLayer().identifier]
        st = Usd.Stage.Open(overlay)

        apply_restructure(st, up, [{'sourceQuery': 'Mega', 'targetParent': '/Scene/Megascans', 'containerType': 'Scope', 'enabled': True}])

        b1 = UsdShade.MaterialBindingAPI(st.GetPrimAtPath('/Scene/Megascans/Mega_Rock/Mesh1')).ComputeBoundMaterial()[0]
        b2 = UsdShade.MaterialBindingAPI(st.GetPrimAtPath('/Scene/Megascans/Mega_Rock/Mesh2')).ComputeBoundMaterial()[0]
        self.assertEqual(str(b1.GetPath()), '/Scene/Materials/RockMat')
        self.assertEqual(str(b2.GetPath()), '/Scene/Megascans/Mega_Mat')


class GroupNodeMergeAndReparentTests(unittest.TestCase):
    def _make_asset(self, folder, filename, root_name, *, meters_per_unit=1.0, offset_x=0.0):
        path = str(pathlib.Path(folder) / filename)
        st = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(st, meters_per_unit)
        root = UsdGeom.Xform.Define(st, f'/{root_name}')
        st.SetDefaultPrim(root.GetPrim())
        mesh = UsdGeom.Cube.Define(st, f'/{root_name}/Mesh')
        if offset_x != 0.0:
            UsdGeom.XformCommonAPI(mesh).SetTranslate((offset_x, 0.0, 0.0))
        mat = UsdShade.Material.Define(st, f'/{root_name}/Mat')
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        st.GetRootLayer().Save()
        return path

    def test_single_input_reparent_drops_input_wrapper_and_merge_preserves_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            rock = self._make_asset(folder, 'rock.usda', 'Rock', meters_per_unit=0.01, offset_x=100.0)
            base_graph = {
                'targetNodeId': 'grp',
                'dependencies': [{'id': 'd1', 'path': rock}],
                'nodes': [
                    {'id': 's1', 'operation': 'source', 'inputDependencyId': 'd1', 'instanced': False},
                    {
                        'id': 'grp',
                        'operation': 'group',
                        'groupName': 'Props',
                        'groupMode': 'reparent',
                        'transform': {'translation': [2.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0], 'scale': [1.0, 1.0, 1.0]},
                    },
                ],
                'edges': [{'id': 'e1', 'source': 's1', 'target': 'grp'}],
            }
            rep_stage, *_ = compile_graph(base_graph)
            mesh = rep_stage.GetPrimAtPath('/Scene/Props/Rock/Mesh')
            self.assertTrue(mesh.IsValid())
            self.assertFalse(rep_stage.GetPrimAtPath('/Scene/Props/Input').IsValid())
            # 100 cm -> 1.0 m, plus Group translation +2.0 m => 3.0 m
            world = UsdGeom.XformCache().GetLocalToWorldTransform(mesh).ExtractTranslation()
            self.assertAlmostEqual(world[0], 3.0, places=4)

            merge_graph = {
                **base_graph,
                'nodes': [base_graph['nodes'][0], {**base_graph['nodes'][1], 'groupMode': 'merge'}],
            }
            merge_stage, *_ = compile_graph(merge_graph)
            mesh_m = merge_stage.GetPrimAtPath('/Scene/Rock/Mesh')
            self.assertTrue(mesh_m.IsValid())
            world_m = UsdGeom.XformCache().GetLocalToWorldTransform(mesh_m).ExtractTranslation()
            self.assertAlmostEqual(world_m[0], 3.0, places=4)

    def test_multi_input_merge_and_reparent_only_use_branch_on_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            rock_cm = self._make_asset(folder, 'rock_cm.usda', 'Rock', meters_per_unit=0.01, offset_x=200.0)
            moss_m = self._make_asset(folder, 'moss_m.usda', 'Moss', meters_per_unit=1.0, offset_x=5.0)
            rock_dup = self._make_asset(folder, 'rock_dup.usda', 'Rock', meters_per_unit=1.0, offset_x=9.0)

            # Non-colliding merge: Rock (cm) + Moss (m) -> /Scene/Rock and /Scene/Moss, no Branch_*
            g_merge = {
                'targetNodeId': 'grp',
                'dependencies': [{'id': 'd1', 'path': rock_cm}, {'id': 'd2', 'path': moss_m}],
                'nodes': [
                    {'id': 's1', 'operation': 'source', 'inputDependencyId': 'd1', 'instanced': False},
                    {'id': 's2', 'operation': 'source', 'inputDependencyId': 'd2', 'instanced': False},
                    {'id': 'grp', 'operation': 'group', 'groupName': 'Cluster', 'groupMode': 'merge'},
                ],
                'edges': [
                    {'id': 'e1', 'source': 's1', 'target': 'grp'},
                    {'id': 'e2', 'source': 's2', 'target': 'grp'},
                ],
            }
            st_merge, *_ = compile_graph(g_merge)
            self.assertFalse(any('Branch_' in str(p.GetPath()) for p in st_merge.Traverse()))
            rock_p = st_merge.GetPrimAtPath('/Scene/Rock/Mesh')
            moss_p = st_merge.GetPrimAtPath('/Scene/Moss/Mesh')
            self.assertTrue(rock_p.IsValid() and moss_p.IsValid())
            self.assertAlmostEqual(UsdGeom.XformCache().GetLocalToWorldTransform(rock_p).ExtractTranslation()[0], 2.0, places=4)
            self.assertAlmostEqual(UsdGeom.XformCache().GetLocalToWorldTransform(moss_p).ExtractTranslation()[0], 5.0, places=4)
            bound_rock, _ = UsdShade.MaterialBindingAPI(rock_p).ComputeBoundMaterial()
            self.assertEqual(str(bound_rock.GetPath()), '/Scene/Rock/Mat')

            # Non-colliding reparent: /Scene/Cluster/Rock and /Scene/Cluster/Moss, no Branch_*
            g_rep = {
                **g_merge,
                'nodes': [*g_merge['nodes'][:2], {'id': 'grp', 'operation': 'group', 'groupName': 'Cluster', 'groupMode': 'reparent'}],
            }
            st_rep, *_ = compile_graph(g_rep)
            self.assertFalse(any('Branch_' in str(p.GetPath()) for p in st_rep.Traverse()))
            self.assertTrue(st_rep.GetPrimAtPath('/Scene/Cluster/Rock/Mesh').IsValid())
            self.assertTrue(st_rep.GetPrimAtPath('/Scene/Cluster/Moss/Mesh').IsValid())

            # Colliding merge: Rock + Rock + Moss -> only the two colliding Rocks get Branch_*, Moss stays /Scene/Moss
            g_col = {
                'targetNodeId': 'grp',
                'dependencies': [
                    {'id': 'd1', 'path': rock_cm},
                    {'id': 'd2', 'path': rock_dup},
                    {'id': 'd3', 'path': moss_m},
                ],
                'nodes': [
                    {'id': 's1', 'operation': 'source', 'inputDependencyId': 'd1', 'instanced': False},
                    {'id': 's2', 'operation': 'source', 'inputDependencyId': 'd2', 'instanced': False},
                    {'id': 's3', 'operation': 'source', 'inputDependencyId': 'd3', 'instanced': False},
                    {'id': 'grp', 'operation': 'group', 'groupName': 'Cluster', 'groupMode': 'merge'},
                ],
                'edges': [
                    {'id': 'e1', 'source': 's1', 'target': 'grp'},
                    {'id': 'e2', 'source': 's2', 'target': 'grp'},
                    {'id': 'e3', 'source': 's3', 'target': 'grp'},
                ],
            }
            st_col, *_ = compile_graph(g_col)
            import hashlib
            b1 = 'Branch_' + hashlib.sha256(b'e1').hexdigest()[:16]
            b2 = 'Branch_' + hashlib.sha256(b'e2').hexdigest()[:16]
            self.assertTrue(st_col.GetPrimAtPath(f'/Scene/{b1}/Rock/Mesh').IsValid())
            self.assertTrue(st_col.GetPrimAtPath(f'/Scene/{b2}/Rock/Mesh').IsValid())
            self.assertTrue(st_col.GetPrimAtPath('/Scene/Moss/Mesh').IsValid())


