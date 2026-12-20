"""Opt-in RTX pixel tests. ORCHFLOW_TEST_FOG_RTX=1; optional ORCHFLOW_TEST_FOG_VDB.

VDB fixture: smoke.vdb from https://www.openvdb.org/download/ (external test asset).
"""
import base64
import copy
import io
import json
import os
import pathlib
import tempfile
import unittest

if os.environ.get('ORCHFLOW_TEST_FOG_RTX') == '1':
    from ovrtx_worker import dispatch, close_viewport
    import numpy as np
    from PIL import Image
    from pxr import Usd, UsdGeom


@unittest.skipUnless(os.environ.get('ORCHFLOW_TEST_FOG_RTX') == '1', 'Opt-in RTX test')
class FogImagingTests(unittest.TestCase):
    def tearDown(self):
        close_viewport()

    def pixels(self, graph, **patch):
        request = dict(operation='render', path='graph://fog', graph=graph, renderer='OmniverseRTX',
                       ovrtxMode='pathTracing', width=320, height=240, maxSamples=64,
                       materials='scene', yaw=20, pitch=10, zoom=1)
        request.update(patch)
        for _ in range(4):
            result = dispatch(copy.deepcopy(request))
        self.assertFalse(result.get('missingAssets'))
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(result['image'].split(',', 1)[1]))).convert('RGB')).astype(float)

    def graph(self, path, config):
        return {'targetNodeId':'fog','nodes':[{'id':'source','operation':'source','inputDependencyId':'asset'},
                {'id':'fog','operation':'fog','fog':config}], 'edges':[{'id':'e','source':'source','target':'fog'}],
                'dependencies':[{'id':'asset','path':str(path)}]}

    def test_atmosphere_pixels_update_disable_and_remove_in_both_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder)/'cube.usda'
            stage = Usd.Stage.CreateNew(str(path))
            cube = UsdGeom.Mesh.Define(stage, '/Cube')
            cube.CreatePointsAttr([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)])
            cube.CreateFaceVertexCountsAttr([4]*6)
            cube.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
            cube.CreateSubdivisionSchemeAttr('none')
            stage.SetDefaultPrim(cube.GetPrim())
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            UsdGeom.SetStageUpAxis(stage, 'Y')
            stage.GetRootLayer().Save()
            original = path.read_bytes()
            for mode in ('pathTracing','realtime'):
                graph = self.graph(path, dict(enabled=False, volumesEnabled=False))
                clear = self.pixels(graph, ovrtxMode=mode)
                graph['nodes'][1]['fog'] = dict(volumesEnabled=False, color=[.1,.3,.8], endDistance=1, distanceDensity=100, heightDensity=100, height=100)
                haze = self.pixels(graph, ovrtxMode=mode)
                diff = abs(haze-clear).mean()
                self.assertGreater(diff, 5, (mode, diff))
                graph['nodes'][1]['fog']['enabled'] = False
                reset = self.pixels(graph, ovrtxMode=mode)
                self.assertLess(abs(reset-clear).mean(), 3)
                graph['targetNodeId'] = 'source'
                removed = self.pixels(graph, ovrtxMode=mode)
                self.assertLess(abs(removed-clear).mean(), 3)
            self.assertEqual(path.read_bytes(), original)

    def character_proxy(self, path):
        from pxr import UsdLux
        stage = Usd.Stage.CreateNew(str(path))
        root = UsdGeom.Xform.Define(stage, '/Character')
        body = UsdGeom.Mesh.Define(stage, '/Character/Body')
        body.CreatePointsAttr([(-.3,-1,-.25),(.3,-1,-.25),(.3,1,-.25),(-.3,1,-.25),
                               (-.3,-1,.25),(.3,-1,.25),(.3,1,.25),(-.3,1,.25)])
        body.CreateFaceVertexCountsAttr([4]*6)
        body.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
        body.CreateSubdivisionSchemeAttr('none')
        body.CreateExtentAttr([(-.3,-1,-.25),(.3,1,.25)])
        body.CreateDisplayColorAttr([(.12,.18,.28)])
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, 'Y')
        light = UsdLux.DistantLight.Define(stage, '/Character/Key')
        light.CreateIntensityAttr(3000)
        light.AddRotateXYZOp().Set((-40,35,0))
        stage.GetRootLayer().Save()

    def test_procedural_tendrils_and_wisps_path_tracing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'character-proxy.usda'
            self.character_proxy(path)
            original = path.read_bytes()
            config = dict(atmosphereEnabled=False, volumesEnabled=False, volumetricEnabled=True,
                          volumetricMode='tendrils', volumetricDensity=.5, volumetricAnisotropy=0,
                          smokeThickness=.018, smokeResolution=512, smokeFilaments=4)
            graph = self.graph(path, config)
            tendrils = self.pixels(graph, width=640, height=480, maxSamples=128)
            config['volumetricMode'] = 'wisps'
            wisps = self.pixels(graph, width=640, height=480, maxSamples=128)
            config['volumetricDensity'] = 0
            clear = self.pixels(graph, width=640, height=480, maxSamples=128)
            for name, pixels in [('tendrils', tendrils), ('wisps', wisps)]:
                changed = int((abs(pixels - clear).mean(axis=2) > 5).sum())
                print(f'{name}: {changed} changed pixels')
                self.assertGreater(changed, 100)
                self.assertLess(changed, clear.shape[0] * clear.shape[1] * .5)
            self.assertGreater(int((abs(tendrils - wisps).mean(axis=2) > 5).sum()), 100)
            config['volumetricDensity'] = .5
            restored = self.pixels(graph, width=640, height=480, maxSamples=128)
            self.assertLess(abs(restored - wisps).mean(), 2)
            config['enabled'] = False
            bypass = self.pixels(graph, width=640, height=480, maxSamples=128)
            self.assertLess(abs(bypass - clear).mean(), 2)
            self.assertEqual(path.read_bytes(), original)
            output = os.environ.get('SUBLAYER_TEST_SMOKE_IMAGES')
            if output:
                for name, pixels in [('tendrils', tendrils), ('wisps', wisps), ('clear', clear)]:
                    Image.fromarray(pixels.astype('uint8')).save(pathlib.Path(output) / f'procedural-{name}.png')

    def test_silk_wisps_path_tracing_two_colors_and_bypass(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'silk-proxy.usda'
            self.character_proxy(path)
            original = path.read_bytes()
            config = dict(atmosphereEnabled=False, volumesEnabled=False, volumetricEnabled=True,
                          volumetricMode='silk', volumetricDensity=.8, volumetricAnisotropy=.15,
                          volumetricColor=[.98,.78,.42], silkSecondaryColor=[.42,.88,.92],
                          silkSecondaryDensity=.75, smokeTendrilCount=2, smokeFilaments=5,
                          smokeResolution=512, smokeThickness=.018, smokeSwirl=.8,
                          silkRibbonWidth=.14, silkTwist=.8)
            graph = self.graph(path, config)
            render = dict(width=720, height=540, maxSamples=128)
            silk = self.pixels(graph, **render)
            config['silkSecondaryDensity'] = 0
            gold = self.pixels(graph, **render)
            config['silkSecondaryDensity'] = .75
            config['volumetricDensity'] = 0
            clear = self.pixels(graph, **render)
            primary_changes = int((abs(gold-clear).mean(axis=2) > 5).sum())
            secondary_changes = int((abs(silk-gold).mean(axis=2) > 5).sum())
            print(f'Silk ribbons: {primary_changes} primary and {secondary_changes} secondary changed pixels')
            self.assertGreater(primary_changes, 100)
            self.assertGreater(secondary_changes, 100)
            self.assertLess(primary_changes + secondary_changes, clear.shape[0] * clear.shape[1] * .5)
            config['volumetricDensity'] = .8
            self.assertLess(abs(self.pixels(graph, **render)-silk).mean(), 2)
            config['silkTwist'] = -.6
            twisted = self.pixels(graph, **render)
            self.assertGreater(int((abs(twisted-silk).mean(axis=2) > 5).sum()), 100)
            config['enabled'] = False
            self.assertLess(abs(self.pixels(graph, **render)-clear).mean(), 2)
            self.assertEqual(path.read_bytes(), original)
            output = os.environ.get('SUBLAYER_TEST_SMOKE_IMAGES')
            if output:
                Image.fromarray(silk.astype('uint8')).save(pathlib.Path(output) / 'silk-wisps.png')
                Image.fromarray(gold.astype('uint8')).save(pathlib.Path(output) / 'silk-primary.png')

    @unittest.skipUnless(os.environ.get('ORCHFLOW_TEST_FOG_VDB'), 'External density VDB fixture not configured')
    def test_real_vdb_density_pixels_bounds_refresh_and_source_preservation(self):
        import hashlib
        path = pathlib.Path(os.environ['ORCHFLOW_TEST_FOG_VDB'])
        original = hashlib.sha256(path.read_bytes()).digest()
        graph = self.graph(path, dict(atmosphereEnabled=False, densityScale=0, volumeColor=[.4,.4,.4]))
        clear = self.pixels(graph)
        graph['nodes'][1]['fog']['densityScale'] = 10
        smoke = self.pixels(graph)
        diff = abs(smoke-clear).mean(axis=2)
        self.assertGreater((diff > 5).sum(), 100)
        self.assertLess((diff > 5).sum(), diff.size*.5)  # localized smoke, not full-frame fog
        with tempfile.TemporaryDirectory() as folder:
            project = pathlib.Path(folder) / 'volume.sublayer'
            project.write_text(json.dumps({
                'version': 2,
                'nodes': [{'id': node['id'], 'data': node} for node in graph['nodes']],
                'edges': graph['edges'],
                'dependencies': graph['dependencies'],
            }), encoding='utf-8')
            imported = {
                'targetNodeId': 'import',
                'nodes': [{'id': 'import', 'operation': 'source', 'inputDependencyId': 'project', 'instanced': False}],
                'edges': [],
                'dependencies': [{'id': 'project', 'path': str(project)}],
            }
            self.assertLess(abs(self.pixels(imported)-smoke).mean(), 2)
        graph['nodes'].append({'id':'haze','operation':'fog','fog':{'volumesEnabled':False,'atmosphereEnabled':False}})
        graph['edges'].append({'id':'tail','source':'fog','target':'haze'})
        graph['targetNodeId']='haze'
        passthrough = self.pixels(graph)
        self.assertLess(abs(passthrough-smoke).mean(), 2)
        graph['nodes'][1]['fog']['densityScale'] = 0
        reset = self.pixels(graph)
        self.assertLess(abs(reset-clear).mean(), 1)
        self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), original)

    @unittest.skipUnless(os.environ.get('ORCHFLOW_TEST_FOG_VDB'), 'External density VDB fixture not configured')
    def test_real_vdb_viewport_hide_and_isolate(self):
        path = pathlib.Path(os.environ['ORCHFLOW_TEST_FOG_VDB'])
        graph = self.graph(path, dict(atmosphereEnabled=False, densityScale=0, volumeColor=[.4, .4, .4]))
        clear = self.pixels(graph)
        graph['nodes'][1]['fog']['densityScale'] = 10
        smoke = self.pixels(graph)
        self.assertGreater((abs(smoke - clear).mean(axis=2) > 5).sum(), 100)
        hidden = self.pixels(graph, hiddenPrims=['/Scene/Volume'])
        self.assertLess(abs(hidden - clear).mean(), 1.5)
        restored = self.pixels(graph, hiddenPrims=[])
        self.assertLess(abs(restored - smoke).mean(), 2.0)
        isolated = self.pixels(graph, isolatedPrim='/Scene/Volume', hiddenPrims=[])
        self.assertLess(abs(isolated - smoke).mean(), 2.0)


if __name__ == '__main__':
    unittest.main()
