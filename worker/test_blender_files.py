import ast
import hashlib
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

# Load file-publication helpers without importing bpy or starting Blender.
tree = ast.parse(pathlib.Path(__file__).with_name('blender_create.py').read_text())
helpers = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('revision', 'publish_pair', 'stable_identity', 'fetch_edits')], type_ignores=[])
namespace = {'os': os, 'hashlib': hashlib}
exec(compile(helpers, 'blender_create.py', 'exec'), namespace)
revision, publish = namespace['revision'], namespace['publish_pair']

class NativeFiles(unittest.TestCase):
    def fixture(self, folder):
        pairs = []
        for name in ('handoff', 'baseline', 'native'):
            source, target = pathlib.Path(folder)/('new-'+name), pathlib.Path(folder)/name
            source.write_bytes(b'new '+name.encode()); target.write_bytes(b'old '+name.encode())
            pairs.append((str(source), str(target)))
        return pairs

    def test_replacement_and_backups(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs = self.fixture(folder)
            backups = publish(pairs, {t for _,t in pairs}, revision([t for _,t in pairs]))
            self.assertEqual(len(backups), 3)
            for _, target in pairs: self.assertTrue(pathlib.Path(target).read_bytes().startswith(b'new'))
            for backup in backups: self.assertTrue(pathlib.Path(backup).read_bytes().startswith(b'old'))

    def test_failure_restores_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs = self.fixture(folder)
            real_replace = os.replace
            def replace(source, target):
                if source == pairs[-1][0]: raise OSError('locked native')
                return real_replace(source, target)
            with patch('os.replace', side_effect=replace):
                with self.assertRaises(OSError): publish(pairs, {t for _,t in pairs}, revision([t for _,t in pairs]))
            for _,target in pairs: self.assertTrue(pathlib.Path(target).read_bytes().startswith(b'old'))

    def test_changed_destination_and_no_consent_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            pairs = self.fixture(folder); expected = revision([t for _,t in pairs])
            with self.assertRaises(RuntimeError): publish(pairs, set(), expected)
            pathlib.Path(pairs[0][1]).write_bytes(b'changed during import')
            with self.assertRaises(RuntimeError): publish(pairs, {t for _,t in pairs}, expected)

    def test_fetch_uses_recorded_export_settings_and_preserves_baseline(self):
        from pxr import Sdf, Usd, UsdGeom
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            native, baseline = folder/'project.blend', folder/'baseline.usdc'
            temporary, destination = folder/'staged.usdc', folder/'edited.usdc'
            native.write_bytes(b'saved native project')
            baseline.write_bytes(b'immutable baseline')
            options = {'export_animation': True, 'export_custom_properties': True, 'meters_per_unit': 0.01, 'relative_paths': False, 'export_textures_mode': 'KEEP'}
            def export(**kwargs):
                stage = Usd.Stage.CreateNew(kwargs['filepath'])
                prim = UsdGeom.Xform.Define(stage, '/Handoff').GetPrim()
                prim.CreateAttribute('userProperties:orchflowRoundTripId', Sdf.ValueTypeNames.String).Set('round-trip')
                stage.GetRootLayer().Save()
                return {'FINISHED'}
            bpy = types.SimpleNamespace(app=types.SimpleNamespace(version_string='5.3.0'),
                ops=types.SimpleNamespace(wm=types.SimpleNamespace(open_mainfile=Mock(return_value={'FINISHED'}), usd_export=Mock(side_effect=export))))
            config = {'native':str(native), 'baseline':str(baseline), 'temporary':str(temporary), 'destination':str(destination),
                'blenderVersion':'5.3.0', 'baselineDigest':hashlib.sha256(baseline.read_bytes()).hexdigest(),
                'roundTripId':'round-trip', 'exporterOptions':options}
            with patch.dict(sys.modules, {'bpy':bpy}), patch.dict(namespace, {'Usd':Usd}):
                namespace['fetch_edits'](config)
            bpy.ops.wm.open_mainfile.assert_called_once_with(filepath=str(native), load_ui=False, use_scripts=False)
            bpy.ops.wm.usd_export.assert_called_once_with(**options, filepath=str(temporary), check_existing=False)
            self.assertTrue(destination.is_file())
            self.assertEqual(baseline.read_bytes(), b'immutable baseline')
