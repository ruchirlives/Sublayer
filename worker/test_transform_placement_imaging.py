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
