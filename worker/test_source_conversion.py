import json
import os
import tempfile
import unittest
from pathlib import Path
from pxr import Usd, UsdGeom
from usd_graph import compile_graph, convert_source_to_usd, delete_source_conversion


class SourceConversionTests(unittest.TestCase):
    def test_linked_project_cache_refresh_and_delete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source.usda'
            project = root / 'original.sublayer'
            cache = root / 'snapshot.usdc'
            s = Usd.Stage.CreateNew(str(source))
            prim = UsdGeom.Cube.Define(s, '/Cube')
            s.SetDefaultPrim(prim.GetPrim())
            prim.CreateSizeAttr(1.0)
            s.GetRootLayer().Save()
            data = {'nodes': [{'id': 'source', 'data': {'operation': 'source', 'inputDependencyId': 'usd', 'instanced': False}}],
                    'edges': [], 'dependencies': [{'id': 'usd', 'path': str(source)}], 'viewport': {'pinnedNodeId': 'source'}}
            project.write_text(json.dumps(data), encoding='utf-8')
            req = {'path': str(project), 'destination': str(cache), 'cacheId': 'source-cache-test', 'sourceProjectFollowPin': True}
            convert_source_to_usd(req)
            graph = {'targetNodeId': 'cache', 'nodes': [{'id': 'cache', 'operation': 'source', 'inputDependencyId': 'cache-file', 'sourceConversionPreserveRoot': True}],
                     'edges': [], 'dependencies': [{'id': 'cache-file', 'path': str(cache)}]}
            def size(reload=False):
                stage, alive, _ = compile_graph(graph, reload=reload)
                self.assertTrue(stage.GetPrimAtPath('/Scene/Cube'))
                return UsdGeom.Cube.Get(stage, '/Scene/Cube').GetSizeAttr().Get()
            self.assertEqual(size(), 1.0)
            prim.GetSizeAttr().Set(3.0)
            s.GetRootLayer().Save()
            self.assertEqual(size(), 1.0)
            with self.assertRaises(ValueError):
                convert_source_to_usd({**req, 'replace': True, 'cacheId': 'wrong'})
            convert_source_to_usd({**req, 'replace': True})
            self.assertEqual(size(reload=True), 3.0)
            with self.assertRaises(ValueError):
                delete_source_conversion({'destination': str(source), 'cacheId': 'source-cache-test'})
            delete_source_conversion({'destination': str(cache), 'cacheId': 'source-cache-test'})
            self.assertFalse(cache.exists())
            self.assertTrue(project.exists())
            self.assertTrue(source.exists())


if __name__ == '__main__':
    unittest.main()
