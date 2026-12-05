"""Resolver diagnostics must respect layer-relative paths and UDIM patterns."""
import pathlib
import tempfile
import unittest
from usd_worker import missing_shader_assets
from pxr import Sdf, Usd, UsdShade


class AssetDiagnosticsTests(unittest.TestCase):
    def test_missing_assets_are_deduplicated_and_resolved_files_are_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / 'present.png').touch()
            stage = Usd.Stage.CreateNew(str(root / 'scene.usda'))
            for name in ('First', 'Second'):
                shader = UsdShade.Shader.Define(stage, '/' + name)
                shader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./missing.png'))
                shader.CreateInput('existing', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./present.png'))
            result = missing_shader_assets(stage, 0)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['path'], './missing.png')
            self.assertEqual(len(result[0]['usedBy']), 2)

    def test_udim_tiles_resolve_relative_to_referenced_layer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            assets = root / 'assets'
            assets.mkdir()
            (assets / 'diffuse.1001.png').touch()
            source = Usd.Stage.CreateNew(str(assets / 'asset.usda'))
            source.DefinePrim('/Asset', 'Xform')
            shader = UsdShade.Shader.Define(source, '/Asset/Texture')
            shader.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./diffuse.<UDIM>.png'))
            source.GetRootLayer().Save()
            stage = Usd.Stage.CreateNew(str(root / 'scene.usda'))
            stage.DefinePrim('/Ref').GetReferences().AddReference('./assets/asset.usda', '/Asset')
            self.assertEqual(missing_shader_assets(stage, 0), [])
            shader.GetInput('file').Set(Sdf.AssetPath('./absent.<UDIM>.png'))
            self.assertEqual(len(missing_shader_assets(stage, 0)), 1)

class DependencyDiscoveryTests(unittest.TestCase):
    def test_discovery_includes_nested_missing_shader_assets_with_absolute_paths(self):
        from usd_worker import dispatch
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder)
            nested=root/'layers';nested.mkdir()
            (nested/'present.png').touch()
            child=Usd.Stage.CreateNew(str(nested/'child.usda'))
            child.DefinePrim('/Asset','Xform')
            shader=UsdShade.Shader.Define(child,'/Asset/Texture')
            shader.CreateIdAttr('UsdUVTexture')
            shader.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./missing.png'))
            shader.CreateInput('other',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./present.png'))
            child.GetRootLayer().Save()
            stage=Usd.Stage.CreateNew(str(root/'scene.usda'))
            stage.DefinePrim('/Ref').GetReferences().AddReference('./layers/child.usda','/Asset')
            stage.GetRootLayer().Save()
            before={p:p.read_bytes() for p in [root/'scene.usda',nested/'child.usda',nested/'present.png']}
            result=dispatch({'operation':'dependencies','path':str(root/'scene.usda')})
            found={pathlib.Path(item['path']).resolve():item['kind'] for item in result['files']}
            self.assertEqual(found[(nested/'missing.png').resolve()],'asset')
            self.assertEqual(found[(nested/'present.png').resolve()],'asset')
            self.assertEqual(found[(nested/'child.usda').resolve()],'usd')
            self.assertNotIn((root/'scene.usda').resolve(),found)
            self.assertEqual(before,{p:p.read_bytes() for p in before})


class MaterialInspectionTests(unittest.TestCase):
    def test_reports_material_contexts_and_subset_bindings_without_editing_files(self):
        from usd_worker import dispatch
        from pxr import UsdGeom
        with tempfile.TemporaryDirectory() as folder:
            path=pathlib.Path(folder)/'material.usda'
            stage=Usd.Stage.CreateNew(str(path))
            mesh=UsdGeom.Mesh.Define(stage,'/Mesh')
            material=UsdShade.Material.Define(stage,'/Looks/Material')
            shader=UsdShade.Shader.Define(stage,'/Looks/Material/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            output=shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(output)
            material.CreateSurfaceOutput('mtlx').ConnectToSource(output)
            subset=UsdGeom.Subset.Define(stage,'/Mesh/Faces')
            subset.CreateElementTypeAttr('face');subset.CreateIndicesAttr([0])
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            stage.GetRootLayer().Save();before=path.read_bytes()
            report=dispatch({'operation':'inspect','path':str(path)})['materialInspection']
            contexts={output['context'] for output in report['materials'][0]['outputs']}
            self.assertEqual(contexts,{'universal','mtlx'})
            self.assertTrue(any(binding['prim']=='/Mesh/Faces' for binding in report['bindings']))
            self.assertIn('UsdPreviewSurface',report['shaderIdentifiers'])
            self.assertIn('materialXDefinitions',report['support'])
            self.assertEqual(path.read_bytes(),before)


class ObjMaterialTests(unittest.TestCase):
    def test_md_unified_obj_keeps_uvs_and_is_local_to_the_node(self):
        from pxr import UsdGeom
        from usd_graph import compile_graph

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            obj = root / 'garment.obj'
            obj.write_text(
                'mtllib garment.mtl\no Body\n'
                'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n'
                'vt 0 0\nvt 0.5 0\nvt 0.5 1\nvt 1 1\n'
                'usemtl Fabric\nf 1/1 2/2 3/3\nusemtl Trim\nf 1/1 3/3 4/4\n'
                'o Sleeve\nusemtl Fabric\nf 2/2 3/3 4/4\n',
                encoding='utf-8',
            )
            mtl = root / 'garment.mtl'
            mtl.write_text(
                'newmtl Trim\nmap_Kd trim.png\nnewmtl Fabric\nmap_Kd atlas.png\n',
                encoding='utf-8',
            )
            (root / 'atlas.png').touch()
            (root / 'trim.png').touch()
            originals = {path: path.read_bytes() for path in (obj, mtl)}
            graph = {
                'targetNodeId': 'md',
                'nodes': [{'id': 'md', 'operation': 'marvelous_designer', 'mdBridgeDependencyId': 'obj'}],
                'edges': [],
                'dependencies': [{'id': 'obj', 'path': obj.as_posix()}],
            }

            def mesh_state(stage):
                return {
                    str(prim.GetPath()): (
                        UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(),
                        UsdGeom.PrimvarsAPI(prim).GetPrimvar('st').ComputeFlattened(),
                    )
                    for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)
                }

            original, original_layers, _ = compile_graph(graph)
            graph['nodes'][0]['mdUnifyMaterial'] = True
            unified, unified_layers, _ = compile_graph(graph)
            self.assertEqual(mesh_state(unified), mesh_state(original))
            materials = [UsdShade.Material(prim) for prim in unified.Traverse() if prim.IsA(UsdShade.Material)]
            self.assertEqual([mat.GetPrim().GetName() for mat in materials], ['Garment'])
            for path in mesh_state(unified):
                binding = UsdShade.MaterialBindingAPI(unified.GetPrimAtPath(path))
                self.assertEqual(binding.ComputeBoundMaterial()[0].GetPath(), materials[0].GetPath())
                self.assertEqual(binding.GetMaterialBindSubsets(), [])
            surface, _, _ = materials[0].ComputeSurfaceSource('mtlx')
            image, _, _ = surface.GetInput('base_color').GetConnectedSource()
            self.assertEqual(image.GetInput('file').Get().path, (root / 'atlas.png').as_posix())

            graph['nodes'][0].pop('mdUnifyMaterial')
            restored, restored_layers, _ = compile_graph(graph)
            self.assertEqual(mesh_state(restored), mesh_state(original))
            self.assertEqual(
                {prim.GetName() for prim in restored.Traverse() if prim.IsA(UsdShade.Material)},
                {'Fabric', 'Trim'},
            )
            self.assertEqual({path: path.read_bytes() for path in originals}, originals)

    def test_garment_obj_binds_textures_in_both_render_contexts(self):
        from pxr import UsdGeom
        from usd_graph import _open_obj_source_stage

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            obj = root / 'garment.obj'
            obj.write_text(
                'mtllib garment.mtl\no Garment\n'
                'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n'
                'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n'
                'usemtl Fabric\nf 1/1 2/2 3/3\nusemtl Trim\nf 1/1 3/3 4/4\n',
                encoding='utf-8',
            )
            mtl = root / 'garment.mtl'
            mtl.write_text(
                'newmtl Fabric\nmap_Kd diffuse.png\nmap_Pr roughness.png\n'
                'map_bump normal.png\nnewmtl Trim\nKd 1 0.5 0\n',
                encoding='utf-8',
            )
            for name in ('diffuse.png', 'roughness.png', 'normal.png'):
                (root / name).touch()

            stage = _open_obj_source_stage(str(obj))
            mesh = stage.GetPrimAtPath('/OBJ/Garment')
            self.assertEqual(len(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').ComputeFlattened()), 6)
            subsets = UsdShade.MaterialBindingAPI(mesh).GetMaterialBindSubsets()
            self.assertEqual(len(subsets), 2)
            bindings = {
                subset.GetPrim().GetName(): UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
                for subset in subsets
            }
            trim = bindings['mat_Trim']
            self.assertTrue(trim.GetSurfaceOutput())
            self.assertFalse(trim.GetSurfaceOutput('mtlx'))

            fabric = bindings['mat_Fabric']
            for context, surface_id, input_name, coords, reader_input, output_type in (
                ('', 'UsdPreviewSurface', 'diffuseColor', 'st', 'varname', Sdf.ValueTypeNames.Float3),
                ('mtlx', 'ND_standard_surface_surfaceshader', 'base_color', 'texcoord', 'geomprop', Sdf.ValueTypeNames.Color3f),
            ):
                with self.subTest(context=context):
                    surface, _, _ = fabric.ComputeSurfaceSource(context)
                    self.assertEqual(surface.GetIdAttr().Get(), surface_id)
                    image, port, _ = surface.GetInput(input_name).GetConnectedSource()
                    self.assertEqual(image.GetOutput(port).GetTypeName(), output_type)
                    self.assertEqual(image.GetInput('file').Get().path, (root / 'diffuse.png').as_posix())
                    uv, _, _ = image.GetInput(coords).GetConnectedSource()
                    self.assertEqual(uv.GetInput(reader_input).Get(), 'st')

            surface, _, _ = fabric.ComputeSurfaceSource('mtlx')
            roughness, _, _ = surface.GetInput('specular_roughness').GetConnectedSource()
            self.assertEqual(UsdShade.Shader(roughness.GetPrim()).GetIdAttr().Get(), 'ND_image_float')
            normal, _, _ = surface.GetInput('normal').GetConnectedSource()
            normal = UsdShade.Shader(normal.GetPrim())
            self.assertEqual(normal.GetIdAttr().Get(), 'ND_normalmap_float')
            image, _, _ = normal.GetInput('in').GetConnectedSource()
            self.assertEqual(image.GetInput('file').Get().path, (root / 'normal.png').as_posix())
