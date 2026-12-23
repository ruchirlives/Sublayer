import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pxr import Gf, Sdr, Usd, UsdGeom, UsdShade

from globalskin_node import apply_globalskin, resolve_globalskin_textures_dir
from usd_graph import compile_graph, globalskin_matches


class GlobalSkinNodeTests(unittest.TestCase):
    def test_mesh_skin_subset_rebound_without_overriding_eye_and_teeth_subsets(self):
        from pxr import Vt
        with tempfile.TemporaryDirectory() as tmp:
            textures = os.path.join(tmp, 'textures')
            os.makedirs(textures)
            with open(os.path.join(textures, 'Head_ColorBaseMH 01.png'), 'wb') as f:
                f.write(b'png')
            stage = Usd.Stage.CreateInMemory()
            mesh = UsdGeom.Mesh.Define(stage, '/Scene/Face')
            binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            original = UsdShade.Material.Define(stage, '/Scene/Skin')
            eye = UsdShade.Material.Define(stage, '/Scene/Eye')
            teeth = UsdShade.Material.Define(stage, '/Scene/Teeth')
            binding.Bind(original)
            for index, material in enumerate((original, eye, teeth)):
                subset = binding.CreateMaterialBindSubset(material.GetPrim().GetName(), Vt.IntArray([index]))
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            self.assertEqual(apply_globalskin(stage, {'pluginFolder': tmp, 'slot': 'head'}), 1)
            head, _ = binding.ComputeBoundMaterial()
            self.assertNotEqual(head.GetPath(), original.GetPath())
            self.assertEqual(UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/Face/Skin')).ComputeBoundMaterial()[0].GetPath(), head.GetPath())
            self.assertEqual(UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/Face/Eye')).ComputeBoundMaterial()[0].GetPath(), eye.GetPath())
            self.assertEqual(UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/Face/Teeth')).ComputeBoundMaterial()[0].GetPath(), teeth.GetPath())

    def test_auto_slot_links_textures_in_place_and_skips_non_skin_meshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex_dir = os.path.join(tmp, 'global_skin', 'textures')
            os.makedirs(tex_dir)
            for fname in (
                'Head_ColorBaseMH 02.png',
                'Body_ColorBaseMH 02.png',
                'Head_AO_MH.png',
                'Body_AO_MH.png',
                'Head_Pores_MH.png',
                'DP_Head_02_MH.png',
                'MicroPore_01_D.png',
                'Head_Freckle_MH.png',
                'MU_Contour_Lips_MH.png',
                'MU_Eyeliner01_MH.png',
            ):
                with open(os.path.join(tex_dir, fname), 'wb') as f:
                    f.write(b'png')

            self.assertEqual(
                os.path.normcase(resolve_globalskin_textures_dir(os.path.join(tmp, 'global_skin'))),
                os.path.normcase(os.path.abspath(tex_dir)),
            )

            stage = Usd.Stage.CreateInMemory()
            root = UsdGeom.Xform.Define(stage, '/Scene')
            stage.SetDefaultPrim(root.GetPrim())
            for name in ('head_lod0_mesh', 'body_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyelashes_lod0_mesh', 'teeth_lod0_mesh'):
                m = UsdGeom.Mesh.Define(stage, f'/Scene/{name}')
                m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
                m.CreateFaceVertexCountsAttr([3])
                m.CreateFaceVertexIndicesAttr([0, 1, 2])

            bound = apply_globalskin(
                stage,
                {
                    'pluginFolder': os.path.join(tmp, 'global_skin'),
                    'slot': 'auto',
                    'skinTone': 2,
                    'porePreset': 2,
                    'frecklesStrength': 0.5,
                    'lipStrength': 0.4,
                    'eyelinerStyle': 1,
                    'eyelinerStrength': 0.8,
                    'microPoreStrength': 0.3,
                },
                node_id='gs-1',
            )
            self.assertEqual(bound, 2)

            head_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/head_lod0_mesh')).ComputeBoundMaterial()
            body_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/body_lod0_mesh')).ComputeBoundMaterial()
            eye_mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath('/Scene/eyeLeft_lod0_mesh')).ComputeBoundMaterial()
            self.assertTrue(head_mat and head_mat.GetPrim().IsValid())
            self.assertTrue(body_mat and body_mat.GetPrim().IsValid())
            self.assertFalse(eye_mat and eye_mat.GetPrim().IsValid())

            # Verify linked external paths (never copied)
            bc_sh = UsdShade.Shader(stage.GetPrimAtPath(head_mat.GetPath().AppendChild('MtlxBaseColor')))
            self.assertEqual(
                os.path.normcase(bc_sh.GetInput('file').Get().path),
                os.path.normcase(os.path.abspath(os.path.join(tex_dir, 'Head_ColorBaseMH 02.png'))),
            )
            # Verify all emitted ND_* shader IDs resolve in OpenUSD Sdr when MaterialX stdlib is loaded
            reg = Sdr.Registry()
            if reg.GetShaderNodeByIdentifier('ND_standard_surface_surfaceshader'):
                for prim in stage.Traverse():
                    if prim.IsA(UsdShade.Shader):
                        sid = UsdShade.Shader(prim).GetIdAttr().Get()
                        if sid and sid.startswith('ND_'):
                            self.assertIsNotNone(reg.GetShaderNodeByIdentifier(sid), f'Missing Sdr node: {sid}')

    def test_makeup_strength_and_tint_keep_shader_network_topology(self):
        from ovrtx_material_delta import plan
        with tempfile.TemporaryDirectory() as tmp:
            texture_dir = os.path.join(tmp, 'textures')
            os.makedirs(texture_dir)
            for name in ('Head_ColorBaseMH 01.png', 'MU_Makeup_MH.png', 'MU_Eyeliner01_MH.png'):
                with open(os.path.join(texture_dir, name), 'wb') as f:
                    f.write(b'png')

            def skin(makeup, lips, eyeliner):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.Mesh.Define(stage, '/Scene/head_mesh')
                apply_globalskin(stage, {
                    'pluginFolder': tmp, 'slot': 'head', 'makeupStrength': makeup,
                    'lipStrength': lips, 'eyelinerStyle': 1, 'eyelinerStrength': eyeliner,
                    'makeupColor': [0.2, 0.4, 0.7], 'lipColor': [0.6, 0.1, 0.1],
                })
                return stage

            before = skin(0, 0, 0)
            after = skin(0.8, 0.5, 0.7)
            def topology(stage):
                return {str(p.GetPath()): (p.GetTypeName(), {a.GetName(): tuple(a.GetConnections())
                        for a in p.GetAuthoredAttributes()}) for p in stage.Traverse()}
            self.assertEqual(topology(before), topology(after))
            self.assertIsNotNone(plan(before.Flatten(), after.Flatten()))
            self.assertIsNotNone(plan(after.Flatten(), before.Flatten()))
            for stage, value in ((before, 0.0), (after, 0.6)):
                amt = next(p for p in stage.Traverse() if p.GetName() == 'MtlxMakeup_Amt')
                self.assertAlmostEqual(UsdShade.Shader(amt).GetInput('in2').Get(), value)

    def test_compile_graph_with_globalskin_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_usd = os.path.join(tmp, 'char.usda')
            s = Usd.Stage.CreateNew(src_usd)
            r = UsdGeom.Xform.Define(s, '/Char')
            s.SetDefaultPrim(r.GetPrim())
            for name in ('body_mesh', 'shirt', 'eyelashes_mesh', 'MeshA', 'MeshA_extra', 'mesha', 'MeshB'):
                UsdGeom.Mesh.Define(s, f'/Char/{name}')
            m = UsdGeom.Mesh.Define(s, '/Char/head_mesh')
            m.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
            m.CreateFaceVertexCountsAttr([3])
            m.CreateFaceVertexIndicesAttr([0, 1, 2])
            s.GetRootLayer().Save()

            tex_dir = os.path.join(tmp, 'global_skin', 'textures')
            os.makedirs(tex_dir)
            with open(os.path.join(tex_dir, 'Head_ColorBaseMH 01.png'), 'wb') as f:
                f.write(b'png')

            graph = {
                'targetNodeId': 'gs',
                'dependencies': [{'id': 'src-file', 'path': src_usd}],
                'nodes': [
                    {'id': 'src', 'operation': 'source', 'inputDependencyId': 'src-file', 'instanced': False},
                    {
                        'id': 'gs',
                        'operation': 'globalskin',
                        'globalSkin': {
                            'pluginFolder': os.path.join(tmp, 'global_skin'),
                            'slot': 'head',
                            'targetQuery': 'head',
                            'skinTone': 1,
                        },
                    },
                ],
                'edges': [{'id': 'e1', 'source': 'src', 'target': 'gs'}],
            }
            stage, *_ = compile_graph(graph, reload=True)
            head_prim = next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName() == 'head_mesh')
            mat, _ = UsdShade.MaterialBindingAPI(head_prim).ComputeBoundMaterial()
            self.assertTrue(mat and mat.GetPrim().IsValid())
            result = globalskin_matches({'graph': graph})
            self.assertTrue(result['texturesReady'])
            self.assertEqual(len(result['matches']), 1)
            self.assertEqual(result['matches'][0]['path'], str(head_prim.GetPath()))
            self.assertTrue(result['matches'][0]['bound'])

            settings = graph['nodes'][1]['globalSkin']
            settings['targetQuery'] = ''
            self.assertEqual(len(globalskin_matches({'graph': graph})['matches']), 1)
            settings['slot'] = 'auto'
            self.assertEqual({m['slot'] for m in globalskin_matches({'graph': graph})['matches']}, {'head', 'body'})
            # Exact picked paths override naming and target each slot independently.
            paths = {p.GetName(): str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}
            settings['headTargetQuery'] = paths['MeshA']
            settings['bodyTargetQuery'] = paths['MeshB']
            result = globalskin_matches({'graph': graph})
            self.assertEqual({m['path']: m['slot'] for m in result['matches']},
                             {paths['MeshA']: 'head', paths['MeshB']: 'body'})
            self.assertTrue(all(m['bound'] for m in result['matches']))
            settings['headTargetQuery'] += ', ' + paths['head_mesh']
            self.assertEqual(len(globalskin_matches({'graph': graph})['matches']), 3)
            settings['bodyTargetQuery'] = paths['MeshA']
            with self.assertRaisesRegex(ValueError, 'both Head and Body'):
                globalskin_matches({'graph': graph})
            settings['headTargetQuery'] = ''
            settings['bodyTargetQuery'] = ''
            settings['targetQuery'] = 'NO_SUCH_MESH'
            self.assertEqual(globalskin_matches({'graph': graph})['matches'], [])
            settings['targetQuery'] = '*head*'
            settings['pluginFolder'] = os.path.join(tmp, 'missing')
            missing = globalskin_matches({'graph': graph})
            self.assertFalse(missing['texturesReady'])
            self.assertFalse(missing['matches'][0]['bound'])

    def test_skin_layer_compositing_keeps_topology_and_updates_texture(self):
        from PIL import Image
        import numpy as np
        from ovrtx_material_delta import plan

        with tempfile.TemporaryDirectory() as tmp:
            tex_dir = os.path.join(tmp, 'textures')
            os.makedirs(tex_dir)
            Image.new('RGB', (16, 16), (200, 160, 140)).save(os.path.join(tex_dir, 'Head_ColorBaseMH 01.png'))
            Image.new('RGB', (16, 16), (128, 128, 128)).save(os.path.join(tex_dir, 'Head_AO_MH.png'))
            Image.new('L', (16, 16), 255).save(os.path.join(tex_dir, 'Head_Freckle_MH.png'))
            Image.new('L', (16, 16), 255).save(os.path.join(tex_dir, 'Head_Veins_MH.png'))

            def build(ao, freckles, veins):
                s = Usd.Stage.CreateInMemory()
                UsdGeom.Mesh.Define(s, '/Scene/head_mesh')
                apply_globalskin(s, {
                    'pluginFolder': tmp,
                    'slot': 'head',
                    'aoStrength': ao,
                    'frecklesStrength': freckles,
                    'veinsStrength': veins,
                })
                return s

            s_off = build(0.0, 0.0, 0.0)
            s_on = build(0.5, 0.6, 0.4)

            def topology(stage):
                return {str(p.GetPath()): (p.GetTypeName(), {a.GetName(): tuple(a.GetConnections())
                        for a in p.GetAuthoredAttributes()}) for p in stage.Traverse()}

            # Toggling AO/Freckles/Veins from 0 -> >0 must NOT change MaterialX shader topology
            self.assertEqual(topology(s_off), topology(s_on))
            self.assertIsNotNone(plan(s_off.Flatten(), s_on.Flatten()))

            # Off links the original base texture directly; On points to a darker composited PNG
            bc_off = next(p for p in s_off.Traverse() if p.GetName() == 'MtlxBaseColor')
            bc_on = next(p for p in s_on.Traverse() if p.GetName() == 'MtlxBaseColor')
            p_off = UsdShade.Shader(bc_off).GetInput('file').Get().path
            p_on = UsdShade.Shader(bc_on).GetInput('file').Get().path
            self.assertEqual(os.path.normcase(p_off), os.path.normcase(os.path.join(tex_dir, 'Head_ColorBaseMH 01.png')))
            self.assertNotEqual(os.path.normcase(p_off), os.path.normcase(p_on))
            self.assertTrue(os.path.isfile(p_on))
            arr_off = np.asarray(Image.open(p_off).convert('RGB'), dtype=np.float32).mean()
            arr_on = np.asarray(Image.open(p_on).convert('RGB'), dtype=np.float32).mean()
            self.assertLess(arr_on, arr_off - 20.0)


if __name__ == '__main__':
    unittest.main()
