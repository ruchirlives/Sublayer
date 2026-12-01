import copy
import json
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

import usd_worker
import usd_graph
import procedural_mtlx
from pxr import Usd, UsdGeom, UsdLux, UsdShade


def proc_node(node_id, kind, **settings):
    return {'id': node_id, 'data': {'kind': kind, **settings}}


def edge(source, target):
    return {'id': f'{source}-{target}', 'source': source, 'target': target}


def source_asset(folder):
    path = pathlib.Path(folder) / 'asset.usda'
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, '/Asset')
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.Cube.Define(stage, '/Asset/Cube')
    UsdGeom.Sphere.Define(stage, '/Asset/Sphere')
    stage.GetRootLayer().Save()
    return path


class ProceduralParameterTests(unittest.TestCase):
    def test_vector_components_drive_scene_and_material_outputs(self):
        pg = {
            'nodes': [
                proc_node('frame', 'frame_input'),
                proc_node('combine', 'combine3', params={'in1': 0.25, 'in2': 0.75}),
                proc_node('split', 'split3'),
                proc_node('intensity', 'parameter_output', targetNodeId='light', parameter='lightIntensityScale'),
                proc_node('roughness', 'output', materialXNodeId='material', ruleId='rule',
                          parameter='specular_roughness'),
                proc_node('metalness', 'output', materialXNodeId='material', ruleId='rule',
                          parameter='metalness'),
            ],
            'edges': [
                {**edge('frame', 'combine'), 'targetHandle': 'in3'},
                edge('combine', 'split'),
                {**edge('split', 'intensity'), 'sourceHandle': 'z'},
                {**edge('split', 'roughness'), 'sourceHandle': 'x'},
                {**edge('split', 'metalness'), 'sourceHandle': 'y'},
            ],
        }
        graph = {
            'nodes': [
                {'id': 'material', 'operation': 'materialx', 'materialXRules': [{'id': 'rule'}]},
                {'id': 'light', 'operation': 'light'},
            ],
            'edges': [edge('material', 'light')],
            'targetNodeId': 'light',
            'proceduralGraph': pg,
        }
        resolved = procedural_mtlx.resolve_scene_parameters(graph, frame=12)
        self.assertEqual(resolved['nodes'][1]['lightIntensityScale'], 12)
        subgraph = procedural_mtlx.collect_rule_subgraph(resolved['proceduralGraph'], 'material', 'rule')

        stage = Usd.Stage.CreateInMemory()
        material = UsdShade.Material.Define(stage, '/Material')
        surface = UsdShade.Shader.Define(stage, '/Material/Surface')
        procedural_mtlx.author_procedural_graph_usd(stage, material.GetPath(), surface, subgraph, None, {})
        root = ET.Element('materialx')
        surface_xml = ET.SubElement(root, 'standard_surface')
        procedural_mtlx.append_procedural_graph_xml(root, surface_xml, subgraph, None, None, {})
        for parameter, index in [('specular_roughness', 0), ('metalness', 1)]:
            extract = surface.GetInput(parameter).GetConnectedSource()[0]
            self.assertEqual(UsdShade.Shader(extract.GetPrim()).GetIdAttr().Get(), 'ND_extract_vector3')
            self.assertEqual(extract.GetInput('index').Get(), index)
            combine = extract.GetInput('in').GetConnectedSource()[0]
            self.assertEqual(UsdShade.Shader(combine.GetPrim()).GetIdAttr().Get(), 'ND_combine3_vector3')
            self.assertEqual(combine.GetInput('in2').Get(), 0.75)
            name = surface_xml.find(f"input[@name='{parameter}']").get('nodename')
            element = root.find(f"extract[@name='{name}']")
            self.assertEqual(element.find("input[@name='index']").get('value'), str(index))
            self.assertEqual(element.find("input[@name='in']").get('nodename'), 'Proc_combine')

    def test_light_scatter_and_shared_material_driver_invalidate_only_their_consumers(self):
        with tempfile.TemporaryDirectory() as folder:
            asset = source_asset(folder)
            graph = {
                'targetNodeId': 'light',
                'dependencies': [{'id': 'asset', 'path': str(asset)}],
                'nodes': [
                    {'id': 'source', 'operation': 'source', 'inputDependencyId': 'asset', 'instanced': False},
                    {'id': 'scatter', 'operation': 'scatter', 'scatter': {'seed': 17, 'passThrough': True}},
                    {'id': 'material', 'operation': 'materialx', 'materialXRules': [
                        {'id': 'rule', 'searchType': 'simple', 'query': 'Cube', 'material': {'name': 'Surface'}},
                    ]},
                    {'id': 'light', 'operation': 'light', 'lightOverrides': [
                        {'lightPath': '/Scene/Lights/Key', 'mode': 'create', 'lightType': 'DistantLight', 'intensity': 10},
                    ]},
                ],
                'edges': [edge('source', 'scatter'), edge('scatter', 'material'), edge('material', 'light')],
                'globalValues': {'amount': 0.4},
                'proceduralGraph': {
                    'nodes': [
                        proc_node('amount', 'global_input', variableId='amount'),
                        proc_node('count', 'constant', params={'value': 2}),
                        proc_node('rough', 'constant', params={'value': 0.2}),
                        proc_node('lighting', 'parameter_output', targetNodeId='light', parameter='lightIntensityScale'),
                        proc_node('placements', 'parameter_output', targetNodeId='scatter', parameter='count'),
                        proc_node('surface', 'output', materialXNodeId='material', ruleId='rule', parameter='specular_roughness'),
                    ],
                    'edges': [edge('amount', 'lighting'), edge('count', 'placements'), edge('rough', 'surface')],
                },
            }

            def compile_scene():
                stage, alive, _ = usd_graph.compile_graph(graph, _disk_cache_threshold=100)
                self.addCleanup(alive.clear)
                return stage

            def intensity(stage):
                return UsdLux.DistantLight.Get(stage, '/Scene/Lights/Key').GetIntensityAttr().Get()

            def bound(stage, name):
                prim = stage.GetPrimAtPath(f'/Scene/Asset/{name}')
                return UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]

            def roughness(material):
                surface = material.ComputeSurfaceSource('mtlx')[0]
                source = surface.GetInput('specular_roughness').GetConnectedSource()[0]
                return source.GetInput('value').Get()

            usd_graph.clear_graph_caches()
            with (
                patch.object(usd_graph, 'apply_scatter', wraps=usd_graph.apply_scatter) as scatter,
                patch.object(usd_graph, 'materialx_rule_selection', wraps=usd_graph.materialx_rule_selection) as select,
                patch.object(procedural_mtlx, 'author_procedural_graph_usd',
                             wraps=procedural_mtlx.author_procedural_graph_usd) as author,
            ):
                initial = compile_scene()
                self.assertAlmostEqual(intensity(initial), 4)
                self.assertAlmostEqual(roughness(bound(initial, 'Cube')), 0.2)
                self.assertEqual((scatter.call_count, select.call_count, author.call_count), (1, 1, 1))

                graph['globalValues']['amount'] = 0.7
                lit = compile_scene()
                self.assertAlmostEqual(intensity(lit), 7)
                self.assertEqual(bound(lit, 'Cube').GetPath(), bound(initial, 'Cube').GetPath())
                self.assertEqual((scatter.call_count, select.call_count, author.call_count), (1, 1, 1))

                graph['proceduralGraph']['nodes'][1]['data']['params']['value'] = 5
                scattered = compile_scene()
                positions = UsdGeom.PointInstancer.Get(scattered, '/Scene/Scatter').GetPositionsAttr().Get()
                self.assertEqual(len(positions), 5)
                self.assertEqual((scatter.call_count, select.call_count, author.call_count), (2, 2, 1))

                graph['nodes'][2]['materialXRules'][0]['query'] = 'Sphere'
                rebound = compile_scene()
                self.assertFalse(bound(rebound, 'Cube'))
                self.assertEqual(bound(rebound, 'Sphere').GetPath(), bound(initial, 'Cube').GetPath())
                self.assertEqual((scatter.call_count, select.call_count, author.call_count), (2, 3, 1))

                graph['proceduralGraph']['edges'][-1] = edge('amount', 'surface')
                graph['globalValues']['amount'] = 0.6
                shared = compile_scene()
                self.assertAlmostEqual(intensity(shared), 6)
                self.assertAlmostEqual(roughness(bound(shared, 'Sphere')), 0.6)
                self.assertEqual((scatter.call_count, select.call_count, author.call_count), (2, 3, 2))

                graph['globalValues']['amount'] = 0.8
                shared_updated = compile_scene()
                self.assertAlmostEqual(intensity(shared_updated), 8)
                self.assertAlmostEqual(roughness(bound(shared_updated, 'Sphere')), 0.8)
                self.assertEqual((scatter.call_count, select.call_count, author.call_count), (2, 3, 3))

    def test_linked_source_overrides_are_per_instance_and_can_be_driven(self):
        with tempfile.TemporaryDirectory() as folder:
            asset = source_asset(folder)
            child = pathlib.Path(folder) / 'child.sublayer'
            persisted = {
                'version': 2,
                'dependencies': [{'id': 'asset', 'path': str(asset)}],
                'globalVariables': [{'id': 'offset', 'name': 'Offset', 'value': 1}],
                'nodes': [
                    {'id': 'source', 'data': {'operation': 'source', 'inputDependencyId': 'asset', 'instanced': False}},
                    {'id': 'transform', 'data': {'operation': 'transform'}},
                ],
                'edges': [edge('source', 'transform')],
                'proceduralGraph': {
                    'nodes': [
                        proc_node('offset', 'global_input', variableId='offset'),
                        proc_node('out', 'parameter_output', targetNodeId='transform', parameter='translation.0'),
                    ],
                    'edges': [edge('offset', 'out')],
                },
            }
            child.write_text(json.dumps(persisted), encoding='utf-8')
            before = child.read_bytes()
            parent = {
                'targetNodeId': 'output',
                'dependencies': [{'id': 'child', 'path': str(child)}],
                'nodes': [
                    {'id': 'a', 'operation': 'source', 'inputDependencyId': 'child',
                     'sourceVariableOverrides': {'offset': 2}},
                    {'id': 'b', 'operation': 'source', 'inputDependencyId': 'child',
                     'sourceVariableOverrides': {'offset': 3}},
                    {'id': 'output', 'operation': 'output'},
                ],
                'edges': [edge('a', 'output'), edge('b', 'output')],
                'globalValues': {'parent-offset': 4},
                'proceduralGraph': {
                    'nodes': [
                        proc_node('offset', 'global_input', variableId='parent-offset'),
                        proc_node('out', 'parameter_output', targetNodeId='b', parameter='global:offset'),
                    ],
                    'edges': [edge('offset', 'out')],
                },
            }

            def scene_offsets(graph):
                stage, alive, _ = usd_graph.compile_graph(graph, _disk_cache_threshold=100)
                cache = UsdGeom.XformCache()
                return sorted(cache.GetLocalToWorldTransform(prim).ExtractTranslation()[0]
                              for prim in stage.Traverse(Usd.TraverseInstanceProxies()) if prim.GetName() == 'Cube')

            self.assertEqual(scene_offsets(parent), [2, 4])
            parent['globalValues']['parent-offset'] = 5
            self.assertEqual(scene_offsets(parent), [2, 5])
            manual = copy.deepcopy(parent)
            manual.pop('proceduralGraph')
            self.assertEqual(scene_offsets(manual), [2, 3])
            manual['nodes'][0].pop('sourceVariableOverrides')
            self.assertEqual(scene_offsets(manual), [1, 3])
            self.assertEqual(child.read_bytes(), before)

    def test_current_frame_drives_scene_and_material_at_fractional_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            asset = source_asset(folder)
            graph = {
                'targetNodeId': 'mat',
                'dependencies': [{'id': 'asset', 'path': str(asset)}],
                'nodes': [
                    {'id': 'source', 'operation': 'source', 'inputDependencyId': 'asset', 'instanced': False},
                    {'id': 'transform', 'operation': 'transform', 'transform': {'translation': [2, 0, 0]}},
                    {'id': 'mat', 'operation': 'materialx', 'materialX': {'name': 'FrameMaterial', 'bindingTargets': ['*']}},
                ],
                'edges': [edge('source', 'transform'), edge('transform', 'mat')],
                'proceduralGraph': {
                    'nodes': [
                        proc_node('frame', 'frame_input'),
                        proc_node('offset', 'parameter_output', targetNodeId='transform',
                                  parameter='translation.0', mappingType='add', strength=0.5),
                        proc_node('normalize', 'multiply', params={'in2': 0.1}),
                        proc_node('roughness', 'output', materialXNodeId='mat', parameter='specular_roughness'),
                    ],
                    'edges': [edge('frame', 'offset'), {**edge('frame', 'normalize'), 'targetHandle': 'in1'},
                              edge('normalize', 'roughness')],
                },
            }
            for frame in (0, 2.5, 7, 2.5):
                stage, keepalive, _ = usd_graph.compile_graph(graph, frame=frame)
                cube = stage.GetPrimAtPath('/Scene/Asset/Cube')
                position = UsdGeom.XformCache().GetLocalToWorldTransform(cube).ExtractTranslation()
                self.assertAlmostEqual(position[0], 2 + frame * 0.5)
                material = UsdShade.MaterialBindingAPI(cube).ComputeBoundMaterial()[0]
                connection = material.ComputeSurfaceSource('mtlx')[0].GetInput('specular_roughness').GetConnectedSource()
                self.assertAlmostEqual(connection[0].GetInput('in2').Get(), 0.1)
                frame_connection = connection[0].GetInput('in1').GetConnectedSource()
                self.assertAlmostEqual(frame_connection[0].GetInput('value').Get(), frame)

            graph['proceduralGraph']['edges'].clear()
            self.assertEqual(usd_graph.resolve_scene_parameters(graph, 2), usd_graph.resolve_scene_parameters(graph, 3))

    def test_linked_frame_input_and_source_mapping_use_the_parent_frame_and_child_base(self):
        with tempfile.TemporaryDirectory() as folder:
            asset = source_asset(folder)
            child = pathlib.Path(folder) / 'seconds.sublayer'
            child.write_text(json.dumps({
                'version': 2,
                'dependencies': [{'id': 'asset', 'path': str(asset)}],
                'globalVariables': [{'id': 'height', 'name': 'Height', 'value': 4}],
                'nodes': [
                    {'id': 'source', 'data': {'operation': 'source', 'inputDependencyId': 'asset', 'instanced': False}},
                    {'id': 'transform', 'data': {'operation': 'transform'}},
                ],
                'edges': [edge('source', 'transform')],
                'proceduralGraph': {
                    'nodes': [
                        proc_node('time', 'frame_input'),
                        proc_node('height', 'global_input', variableId='height'),
                        proc_node('x', 'parameter_output', targetNodeId='transform', parameter='translation.0'),
                        proc_node('y', 'parameter_output', targetNodeId='transform', parameter='translation.1'),
                    ],
                    'edges': [edge('time', 'x'), edge('height', 'y')],
                },
            }), encoding='utf-8')
            parent = {
                'targetNodeId': 'child',
                'dependencies': [{'id': 'file', 'path': str(child)}],
                'nodes': [{'id': 'child', 'operation': 'source', 'inputDependencyId': 'file'}],
                'proceduralGraph': {
                    'nodes': [
                        proc_node('time', 'frame_input'),
                        proc_node('height', 'parameter_output', targetNodeId='child',
                                  parameter='global:height', mappingType='mix', strength=0.5),
                    ],
                    'edges': [edge('time', 'height')],
                },
            }
            for frame, base in ((2, 4), (8, 4), (8, 10), (2, 10)):
                if base == 10:
                    parent['nodes'][0]['sourceVariableOverrides'] = {'height': base}
                stage, keepalive, _ = usd_graph.compile_graph(parent, frame=frame)
                cube = next(p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.GetName() == 'Cube')
                position = UsdGeom.XformCache().GetLocalToWorldTransform(cube).ExtractTranslation()
                self.assertAlmostEqual(position[0], frame)
                self.assertAlmostEqual(position[1], (base + frame) * 0.5)

            parent['proceduralGraph']['nodes'][1]['data']['mappingType'] = 'multiply'
            resolved = usd_graph.resolve_scene_parameters(parent, 3)
            self.assertEqual(resolved['nodes'][0]['sourceVariableOverrides']['height'], 30)
