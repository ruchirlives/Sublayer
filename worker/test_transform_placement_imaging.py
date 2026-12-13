"""Headless surface placement on Storm or the standalone RTX runtime."""
import os
import tempfile
import unittest

from usd_worker import dispatch as usd_dispatch

RTX = os.environ.get('ORCHFLOW_TEST_TRANSFORM_RTX') == '1'
if RTX:
    from ovrtx_worker import dispatch, close_viewport
else:
    from usd_worker import dispatch, close_viewport


@unittest.skipUnless(os.environ.get('ORCHFLOW_USD_ROOT') or RTX, 'Imaging runtime not configured')
class TransformPlacementImagingTests(unittest.TestCase):
    def test_scoped_transform_gizmo_uses_object_pivot_and_shared_selection(self):
        from test_graph import GraphTests, graph
        from pxr import Gf, UsdGeom
        from usd_graph import compile_graph

        self.addCleanup(close_viewport)
        with tempfile.TemporaryDirectory() as folder:
            path, source = GraphTests().fixture(folder)
            first = UsdGeom.XformCommonAPI(source.GetPrimAtPath('/Asset/Cube'))
            first.SetTranslate(Gf.Vec3d(4, 0, 0))
            first.SetPivot(Gf.Vec3f(1, 0, 0))
            second = UsdGeom.Cube.Define(source, '/Asset/cube')
            second.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
            source.GetRootLayer().Save()
            spec = graph(path)
            spec['targetNodeId'] = 'left'
            node = spec['nodes'][2]
            node['transform'] = {'translation': [10, 0, 0]}
            a, b = '/Scene/Asset/Cube', '/Scene/Asset/cube'
            node['transformTargets'] = [
                {'id': 'a', 'pattern': a, 'paths': [a], 'independent': True},
                {'id': 'b', 'pattern': b, 'paths': [b], 'independent': True},
            ]
            request = dict(operation='render', graph=spec, materials='solid', width=320, height=320,
                           renderer='OmniverseRTX' if RTX else 'HdStormRendererPlugin', ovrtxMode='realtime',
                           cameraSession='transform-selection', transformGizmoNodeId='left')
            clicked = {'key': 'single', 'prim': a, 'editRowId': 'a'}
            self.assertEqual(dispatch(dict(request, transformEdit=clicked))['transformEdit']['pivot'], [15, 0, 0])
            node['transformTargets'][0]['transform'] = {'translation': [0, 2, 0]}
            picked = dispatch(dict(request, transformEdit=clicked))['transformEdit']
            self.assertEqual(picked['paths'], [a])
            self.assertEqual(picked['pivot'], [15, 2, 0])

            group = {'key': 'both', 'rowIds': ['a', 'b'], 'editRowId': 'both'}
            selected = dispatch(dict(request, transformEdit=group))['transformEdit']
            self.assertEqual(selected['paths'], [a, b])
            self.assertEqual(selected['pivot'], [12.5, 1, 0])
            node['transformTargets'].append({'id': 'both', 'pattern': f'{a}, {b}', 'paths': [a, b],
                                             'independent': True, 'transform': {'translation': [0, 0, 3]}})
            self.assertEqual(dispatch(dict(request, transformEdit=group))['transformEdit']['pivot'], [12.5, 1, 3])
            placement = usd_dispatch(dict(operation='place_transform', graph=spec, edit=clicked))
            self.assertEqual(placement['pivot'], [4, 0, 0])
            self.assertEqual(placement['translation'], [0, 2, 0])

            node['transform'] = {'translation': [10, 4, 0]}
            whole = dispatch(dict(request, transformEdit={'key': 'whole'}))
            self.assertEqual(whole['transformEdit']['pivot'], whole['cameraAnchor']['center'])
            whole = whole['transformEdit']
            self.assertEqual(whole['paths'], [])
            self.assertEqual(whole['translation'], [10, 4, 0])
            stage, layers, _ = compile_graph(spec)
            cache = UsdGeom.XformCache()
            self.assertEqual(list(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(a)).ExtractTranslation()), [14, 6, 3])
            self.assertEqual(list(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b)).ExtractTranslation()), [10, 4, 3])

    def test_orbit_and_pick_buttons_skip_volumes_and_fog_boundaries(self):
        from pathlib import Path
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdVol

        self.addCleanup(close_viewport)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'fog-pick.usda')
            stage = Usd.Stage.CreateNew(path)
            UsdGeom.SetStageUpAxis(stage, 'Y')
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            UsdVol.Volume.Define(stage, '/Volume')
            boundary = UsdGeom.Cube.Define(stage, '/FogBoundary')
            boundary.AddTranslateOp().Set(Gf.Vec3d(0, 0, 3))
            boundary.GetPrim().CreateAttribute('sublayer:fog:sourceVolume', Sdf.ValueTypeNames.String).Set('/Volume')
            target = UsdGeom.Cube.Define(stage, '/Target')
            mesh = UsdGeom.Mesh.Define(stage, '/Mesh')
            mesh.CreatePointsAttr([(-1, -1, -2), (1, -1, -2), (1, 1, -2), (-1, 1, -2)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateSubdivisionSchemeAttr('none')
            material = UsdShade.Material.Define(stage, '/SurfaceMaterial')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            hidden = UsdGeom.Sphere.Define(stage, '/Hidden')
            hidden.AddTranslateOp().Set(Gf.Vec3d(0, 0, 2))
            hidden.MakeInvisible()
            stage.GetRootLayer().Save()

            request = dict(operation='render', path=path, materials='solid', width=480, height=480,
                           renderer='OmniverseRTX' if RTX else 'HdStormRendererPlugin',
                           ovrtxMode='realtime', projection='orthographic', yaw=0, pitch=0,
                           cameraSession='orbit-volume', pick=[0.5, 0.5], pickOrbit=True)
            picked = dispatch(request)
            self.assertEqual(picked['pickedPrim'], '/Volume' if RTX else '/FogBoundary')
            orbit = picked['pickedOrbit']
            self.assertEqual(orbit['prim'], '/Target')
            self.assertAlmostEqual(orbit['point'][2], 1.0, places=4)

            rejected = dispatch(dict(request, orbitPivotTarget='/Volume', orbitPivotPoint=[0, 0, 3], orbitPivotSeq=1))
            self.assertEqual(rejected['cameraAnchor']['center'], picked['cameraAnchor']['center'])
            applied = dispatch(dict(request, orbitPivotTarget=orbit['prim'], orbitPivotPoint=orbit['point'], orbitPivotSeq=2))
            self.assertEqual(applied['cameraAnchor']['center'], orbit['point'])
            mesh_hit = dispatch(dict(request, hiddenPrims=[str(target.GetPath())]))['pickedOrbit']
            self.assertEqual(mesh_hit['prim'], '/Mesh')
            self.assertAlmostEqual(mesh_hit['point'][2], -2.0, places=4)
            no_target = dispatch(dict(request, hiddenPrims=[str(target.GetPath()), str(mesh.GetPath())]))
            self.assertIsNone(no_target['pickedOrbit'])

            button_request = dict(request, pickOrbit=False, pickSkipVolumes=True)
            picked = dispatch(button_request)
            self.assertEqual(picked['pickedPrim'], '/Target')
            self.assertAlmostEqual(picked['pickedPoint'][2], 1.0, places=4)
            mesh_pick = dispatch(dict(button_request, hiddenPrims=[str(target.GetPath())]))
            self.assertEqual(mesh_pick['pickedPrim'], '/Mesh')
            self.assertEqual(mesh_pick['pickedMaterial'], '/SurfaceMaterial')
            placement = dispatch(dict(button_request, pickSurface=True))
            self.assertEqual(placement['pickedPrim'], '/Target')
            self.assertAlmostEqual(placement['pickedPoint'][2], 1.0, places=4)
            self.assertIsNone(dispatch(dict(button_request, hiddenPrims=['/Target', '/Mesh']))['pickedPrim'])

    def test_surface_hit_places_the_composed_gizmo(self):
        from test_graph import GraphTests, graph
        from pxr import Gf

        self.addCleanup(close_viewport)
        with tempfile.TemporaryDirectory() as folder:
            path, _source = GraphTests().fixture(folder)
            spec = graph(path)
            spec['targetNodeId'] = 'left'
            request = {
                'operation': 'render', 'graph': spec, 'materials': 'solid',
                'renderer': 'OmniverseRTX' if RTX else 'HdStormRendererPlugin',
                'ovrtxMode': 'realtime', 'projection': 'orthographic',
                'width': 480, 'height': 480, 'yaw': 0, 'pitch': 0,
                'cameraSession': 'transform-placement', 'transformGizmoNodeId': 'left',
            }
            first = dispatch(dict(request, pickSurface=True, pick=[0.5, 0.5]))
            hit = dispatch(dict(request, pickSurface=True, pick=[0.53, 0.5]))
            self.assertEqual(hit['pickedPrim'], '/Scene/Asset/Cube')
            point = hit['pickedPoint']
            self.assertAlmostEqual(point[2], 1.0, places=3)
            self.assertGreater(point[0] - first['pickedPoint'][0], 0.08)
            miss = dispatch(dict(request, pickSurface=True, pick=[0.02, 0.02]))
            self.assertIsNone(miss['pickedPoint'])

            placement = usd_dispatch({'operation': 'place_transform', 'graph': spec, 'point': point})
            spec['nodes'][2]['transform'].update(placement)
            moved = dispatch(dict(request, pickSurface=True, pick=[0.5, 0.5]))
            anchor = moved['cameraAnchor']
            pivot = Gf.Vec3d(*anchor['center']) + Gf.Vec3d(*anchor['gizmoOffset'])
            self.assertTrue(Gf.IsClose(pivot, Gf.Vec3d(*point), 1e-6))
            self.assertEqual(moved['pickedPrim'], '/Scene/Asset/Cube')
            self.assertAlmostEqual(moved['pickedPoint'][2], point[2] + 1.0, places=3)
