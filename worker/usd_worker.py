"""Upstream OpenUSD inspection and persistent offscreen Hydra rendering worker.

The process owns its Qt GL context and USD stage. It never writes source assets.
In --serve mode protocol records are prefixed, keeping native stdout diagnostics
separate from responses. Writes are restricted to explicit handoff/publication
operations whose context and destinations are validated by the Rust backend.
"""
import base64
import atexit
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
import functools
import usd_graph
import fog
if 'compile_graph' not in globals():
    from usd_graph import compile_graph, coordinate_preflight, export_handoff, materialx_document, materialx_rule_matches, asset_override_inputs, reuse_handoff, inspect_stage_materials, inspect_stage_lights, inspect_stage_curves, inspect_stage_skeletons, export_character_body, export_md_bridge_handoff, convert_source_to_usd, clear_graph_caches, query_scene_children, compute_material_users, resolve_prim_material, _open_source_stage, _build_transform_matrix
from usd_graph import editable_hair_node_id, graph_after_groom_commit, groom_frame_view, open_hair_preview_stage

if 'review_publication' not in globals():
    from usd_publish import review_publication, publish_reviewed, reconcile_upstream, validate_manual_baseline, create_live_adjustment

_PROTOCOL = 'ORCHFLOW:'
_viewport = None
_dll_dirs = []
_native_runtime_libraries = []


def report_status(phase, details=None):
    try:
        payload = {"phase": phase}
        if details:
            payload["details"] = details
        sys.stdout.write("ORCHFLOW_STATUS:" + json.dumps(payload) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _configure_aurora_runtime():
    """Register an installed Autodesk Aurora Hydra delegate if present."""
    candidates = [os.environ.get('ORCHFLOW_AURORA_ROOT')]
    worker_dir = os.environ.get('ORCHFLOW_WORKER_DIR')
    if worker_dir:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(worker_dir)), 'runtimes', 'aurora'))
    local_app = os.environ.get('LOCALAPPDATA')
    if local_app:
        candidates.append(os.path.join(local_app, 'Sublayer', 'runtimes', 'aurora'))
    candidates.append('I:/AI/Sublayer/renderers/aurora')
    aurora_root = next((os.path.abspath(c) for c in candidates if c and os.path.isdir(c)), None)
    if not aurora_root:
        return
    manifest_path = os.path.join(aurora_root, 'runtime.json')
    binary_rel = 'bin'
    plugin_rel = os.path.join('bin', 'usd', 'hdAurora', 'resources', 'plugInfo.json')
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, 'r', encoding='utf-8-sig') as handle:
                manifest = json.load(handle)
            binary_rel = manifest.get('binaryRoot') or binary_rel
            plugin_rel = manifest.get('pluginInfo') or plugin_rel
        except Exception as exc:
            sys.stderr.write(f'Aurora manifest unreadable ({manifest_path}): {exc}\n')
            return
    binary_root = os.path.abspath(os.path.join(aurora_root, binary_rel))
    plugin_info = os.path.abspath(os.path.join(aurora_root, plugin_rel))
    if not os.path.isdir(binary_root) or not os.path.isfile(plugin_info):
        sys.stderr.write(f'Aurora runtime incomplete at {aurora_root}; skipping Hydra plugin registration.\n')
        return
    dll_dirs = [binary_root]
    usd_plugin_dir = os.path.join(binary_root, 'usd')
    if os.path.isdir(usd_plugin_dir):
        dll_dirs.append(usd_plugin_dir)
    for directory in dll_dirs:
        if hasattr(os, 'add_dll_directory'):
            _dll_dirs.append(os.add_dll_directory(directory))
    current_path = os.environ.get('PATH', '')
    os.environ['PATH'] = os.pathsep.join(dll_dirs + ([current_path] if current_path else []))
    plugin_dir = os.path.dirname(plugin_info)
    existing_plugins = [p for p in os.environ.get('PXR_PLUGINPATH_NAME', '').split(os.pathsep) if p]
    if plugin_dir not in existing_plugins:
        os.environ['PXR_PLUGINPATH_NAME'] = os.pathsep.join(existing_plugins + [plugin_dir])


def configure_runtime():
    # USD stack tracing and OIIO must share the OS debugging libraries, not
    # incompatible copies found on PATH (for example Oculus runtime dbghelp).
    if os.name=='nt':
        import ctypes
        system=os.path.join(os.environ.get('SystemRoot','C:/Windows'),'System32')
        for name in ('dbghelp.dll','dbgeng.dll'):
            _native_runtime_libraries.append(ctypes.WinDLL(os.path.join(system,name)))
    root = os.environ.get('ORCHFLOW_USD_ROOT')
    if not root:
        return
    root = os.path.abspath(root)
    sys.path.insert(0, os.path.join(root, 'lib', 'python'))
    for folder in ('bin', 'lib', os.path.join('plugin', 'usd')):
        directory = os.path.join(root, folder)
        if os.path.isdir(directory) and hasattr(os, 'add_dll_directory'):
            _dll_dirs.append(os.add_dll_directory(directory))
    os.environ['PATH'] = os.pathsep.join([
        os.path.join(root, 'bin'),
        os.path.join(root, 'lib'),
        os.path.join(root, 'plugin', 'usd'),
        os.environ.get('PATH', ''),
    ])
    os.environ.setdefault('PXR_MTLX_STDLIB_SEARCH_PATHS', os.path.join(root, 'libraries'))
    _configure_aurora_runtime()



configure_runtime()

if 'compute_visible_geometry_bounds' not in globals():
    from viewport_bounds import compute_visible_geometry_bounds, compute_selection_bounds, isolate_prim_in_stage, apply_viewport_visibility, raycast_prim_hit, raycast_stage_mesh_hit, is_excluded_mesh_pick, transform_gizmo_translation
from viewport_bounds import is_volume_pick, raycast_through_volume, transform_edit_view


@functools.lru_cache(maxsize=1)
def material_capabilities():
    try:
        from pxr import Sdr
        registry=Sdr.Registry()
        names=[str(name) for name in registry.GetShaderNodeIdentifiers()]
        return {'previewSurfaceDefinition':bool(registry.GetShaderNodeByIdentifier('UsdPreviewSurface')),
                'materialXDefinitions':sum(name.startswith('ND_') for name in names),
                'openPBRDefinitions':[name for name in names if 'open_pbr' in name.lower() or 'openpbr' in name.lower()],
                'note':'Installed shader definitions do not guarantee renderer feature parity or native shader conversion.'}
    except ImportError as error:
        return {'previewSurfaceDefinition':False,'materialXDefinitions':0,'openPBRDefinitions':[], 'note':str(error)}


def inspect_materials(stage):
    from pxr import Usd, UsdGeom, UsdShade
    materials,bindings,shaders=[],[],set()
    inspected=0
    truncated=False
    for prim in iter_scene_and_prototype_prims(stage):
        inspected+=1
        if inspected>50000:
            truncated=True;break
        if prim.IsA(UsdShade.Shader):
            identifier=UsdShade.Shader(prim).GetIdAttr().Get()
            if identifier:shaders.add(str(identifier))
        if prim.IsA(UsdShade.Material) and len(materials)<500:
            outputs=[]
            for output in UsdShade.Material(prim).GetSurfaceOutputs():
                name=str(output.GetFullName())
                context=':'.join(name.split(':')[1:-1]) or 'universal'
                outputs.append({'context':context,'connections':[str(path) for path in output.GetAttr().GetConnections()]})
            materials.append({'path':str(prim.GetPath()),'outputs':outputs})
        if (prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset)) and len(bindings)<500:
            bound={}
            for purpose in ('allPurpose','preview','full'):
                material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)
                if material:bound[purpose]=str(material.GetPath())
            if bound:bindings.append({'prim':str(prim.GetPath()),'materials':bound})
    return {'materials':materials,'bindings':bindings,'shaderIdentifiers':sorted(shaders),
            'missingTextures':missing_shader_assets(stage,stage.GetStartTimeCode()),
            'limits':{'materialRows':500,'bindingRows':500,'visitedPrims':inspected,'truncated':truncated or len(materials)>=500 or len(bindings)>=500},
            'support':material_capabilities()}


def finite_number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be finite and between {low} and {high}')
    return float(value)


if 'missing_shader_assets' not in globals():
    from material_preview import audit_stage_shaders, iter_scene_and_prototype_prims, missing_shader_assets, invalid_shader_inputs, selective_material_preview


_outline_cache=None

def scene_children(request):
    from pxr import Usd
    global _outline_cache, _viewport
    graph=request.get('graph');graph=json.loads(graph) if isinstance(graph,str) else graph
    graph=usd_graph.resolve_scene_parameters(graph, request.get('frame', 0.0))
    def _outline_norm(g):
        if not isinstance(g, dict) or not isinstance(g.get('nodes'), list):
            return g
        return {**g, 'nodes': [{**n, 'pose': None} if isinstance(n, dict) and n.get('operation') == 'pose' else n for n in g['nodes']]}
    key=json.dumps(_outline_norm(graph),sort_keys=True) if graph else request.get('path')
    if not key:raise ValueError('Choose a stage to inspect')
    reload_flag=bool(request.get('reload'))
    if not reload_flag and _viewport is not None and _viewport.stage is not None:
        vp_key=json.dumps(graph,sort_keys=True) if graph else None
        if (_viewport.path==key) or (vp_key and getattr(_viewport,'outline_key',None)==vp_key):
            return query_scene_children(_viewport.stage,request)
    if _outline_cache is None or _outline_cache[0]!=key or reload_flag:
        if graph:
            import usd_graph as _ug
            _prev_skip=getattr(_ug,'_SKIP_SIMULATION',False)
            _ug._SKIP_SIMULATION=True
            try:
                stage,alive,_=compile_graph(graph,reload_flag)
            finally:
                _ug._SKIP_SIMULATION=_prev_skip
        else:
            stage=Usd.Stage.Open(key);alive=[]
            if stage and reload_flag:stage.Reload()
        if not stage:raise ValueError('Unable to open scene hierarchy')
        _outline_cache=(key,stage,alive)
    return query_scene_children(_outline_cache[1],request)


class ViewportSelection:
    """Resolve material clicks on the original stage, independent of preview shading.

    Binding relationships are uniform. Cache until USD changes, not camera motion.
    No stage opinions or instanceability are modified by selection.
    """
    def __init__(self,stage):
        from pxr import Tf,Usd
        self.stage=stage
        self.material_users=None
        self.results={}
        self.notice=Tf.Notice.Register(Usd.Notice.ObjectsChanged,self._changed,stage)

    def _changed(self,notice,sender):
        self.material_users=None
        self.results.clear()

    def _bindings(self):
        return compute_material_users(self.stage)

    def resolve(self,paths):
        from pxr import Sdf,UsdShade
        if not isinstance(paths,list) or len(paths)>1000 or any(not isinstance(path,str) for path in paths):raise ValueError('Invalid selected prim paths')
        key=tuple(paths)
        if key in self.results:return self.results[key]
        selected=set();materials=set();meshes=set()
        for text in paths:
            path=Sdf.Path(text)
            if not path.IsAbsolutePath() or not (path.IsPrimPath() or path==Sdf.Path.absoluteRootPath):raise ValueError('Selection requires absolute prim paths')
            prim=self.stage.GetPrimAtPath(path)
            if not prim:continue
            if prim.IsA(UsdShade.Material):materials.add(str(path))
            else:selected.add(str(path))
        if materials:
            if self.material_users is None:self.material_users=self._bindings()
            for material in materials:meshes.update(self.material_users.get(material,()))
        selected.update(meshes)
        result=(sorted(selected),{'materialCount':len(materials),'meshCount':len(meshes)})
        if len(self.results)>=16:self.results.clear()
        self.results[key]=result
        return result

    def close(self):
        self.notice.Revoke()
        self.stage=None
        self.material_users=None
        self.results.clear()


from usd_graph import transform_only_node as _transform_only_node


def _define_bbox_mesh(stage, path, box_min, box_max):
    from pxr import UsdGeom
    x0, y0, z0 = float(box_min[0]), float(box_min[1]), float(box_min[2])
    x1, y1, z1 = float(box_max[0]), float(box_max[1]), float(box_max[2])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ])
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr([
        0, 3, 2, 1,
        4, 5, 6, 7,
        0, 1, 5, 4,
        2, 3, 7, 6,
        0, 4, 7, 3,
        1, 2, 6, 5,
    ])
    return mesh


def _viewport_evaluation_graph(graph, bounds, omit_lights=False):
    """Fold presentation-only nodes at the end of the preview graph."""
    if not graph:
        return graph, False
    nodes, edges = graph.get('nodes', []), graph.get('edges', [])
    lookup = {node['id']: node for node in nodes}
    incoming = {nid: [] for nid in lookup}
    outgoing = {nid: set() for nid in lookup}
    edge_ids = set()
    for edge in edges:
        if edge['id'] in edge_ids or edge['target'] not in lookup or edge['source'] not in lookup:
            return graph, False
        edge_ids.add(edge['id'])
        incoming[edge['target']].append(edge['source'])
        outgoing[edge['source']].add(edge['target'])
    target = graph.get('targetNodeId')
    if target not in lookup or len(lookup) != len(nodes):
        return graph, False

    removed = set()
    omitted_lights = False
    while outgoing[target] <= removed:
        # Once a terminal node is removed, its input can still feed a different branch.
        if len(incoming[target]) != 1:
            break
        op = lookup[target]['operation']
        overrides = lookup[target].get('lightOverrides') or []
        light_only = bounds and omit_lights and op == 'light' and isinstance(overrides, list) and all(
            isinstance(item, dict) and item.get('mode') == 'create'
            and isinstance(item.get('lightPath'), str)
            and re.fullmatch(r'/Scene/Lights/(?:[A-Za-z_][A-Za-z_0-9]*/)*[A-Za-z_][A-Za-z_0-9]*', item['lightPath'])
            for item in overrides
        )
        camera_only = op == 'camera' and not lookup[target].get('cameraOverrides')
        if not camera_only and not (bounds and op == 'materialx') and not light_only:
            break
        omitted_lights |= light_only
        removed.add(target)
        target = incoming[target][0]

    nodes = [node for node in nodes if node['id'] not in removed]
    shade_merge = bounds and lookup[target]['operation'] == 'materialx' and len(incoming[target]) > 1
    if shade_merge:
        # Output uses the same multi-input composition and stable branch names.
        nodes = [
            {**{k: v for k, v in node.items() if k not in ('materialX', 'materialXRules')}, 'operation': 'output'}
            if node['id'] == target else node for node in nodes
        ]
    if not removed and not shade_merge:
        return graph, False
    result = {**graph, 'targetNodeId': target, 'nodes': nodes,
              'edges': [edge for edge in edges if edge['target'] not in removed]}
    if bounds:
        if not any(node['operation'] == 'materialx' for node in nodes):
            result.pop('proceduralGraph', None)
        def strings(value):
            if isinstance(value, dict):
                for item in value.values():
                    yield from strings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from strings(item)
            elif isinstance(value, str):
                yield value
        referenced = set(strings(nodes)) | set(strings(result.get('proceduralGraph')))
        deps = graph.get('dependencies', [])
        if len({dep['id'] for dep in deps}) != len(deps):
            return graph, False
        result['dependencies'] = [dep for dep in deps if dep['id'] in referenced]
    return result, omitted_lights


def _sync_bounds_proxy(stage, session, frame, enable, refresh=False):
    from pxr import Sdf, Usd, UsdGeom
    proxy_path = Sdf.Path('/Render/BoundsProxy')
    scene_prim = stage.GetPrimAtPath('/Scene')
    has_proxy = bool(session.GetPrimAtPath(proxy_path))
    if not enable:
        if has_proxy:
            with Usd.EditContext(stage, session):
                stage.RemovePrim(proxy_path)
        return

    if has_proxy and not refresh:
        return

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode(frame),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    xforms = UsdGeom.XformCache(Usd.TimeCode(frame))
    with Usd.EditContext(stage, session):
        if has_proxy:
            stage.RemovePrim(proxy_path)
        UsdGeom.Scope.Define(stage, '/Render')
        UsdGeom.Scope.Define(stage, proxy_path)
        targets = list(scene_prim.GetChildren()) if (scene_prim and scene_prim.IsValid()) else list(stage.GetPseudoRoot().GetChildren())
        box_idx = 0
        for child in targets:
            if child.GetPath() == Sdf.Path('/Render'):
                continue
            if child.IsA(UsdGeom.Imageable) and UsdGeom.Imageable(child).ComputeVisibility(Usd.TimeCode(frame)) == UsdGeom.Tokens.invisible:
                continue
            if child.IsA(UsdGeom.PointInstancer):
                src_inst = UsdGeom.PointInstancer(child)
                proto_targets = src_inst.GetPrototypesRel().GetTargets()
                if not proto_targets:
                    continue
                dst_inst_path = proxy_path.AppendChild(f'Inst_{box_idx}')
                box_idx += 1
                dst_inst = UsdGeom.PointInstancer.Define(stage, dst_inst_path)
                dst_inst.MakeMatrixXform().Set(xforms.GetLocalToWorldTransform(child))
                proto_scope = dst_inst_path.AppendChild('Prototypes')
                UsdGeom.Scope.Define(stage, proto_scope)
                dst_protos = []
                for p_idx, p_target in enumerate(proto_targets):
                    p_prim = stage.GetPrimAtPath(p_target)
                    b_min, b_max = (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)
                    if p_prim and p_prim.IsValid():
                        bound = bbox_cache.ComputeLocalBound(p_prim).ComputeAlignedRange()
                        if not bound.IsEmpty():
                            b_min, b_max = bound.GetMin(), bound.GetMax()
                    bp_path = proto_scope.AppendChild(f'Box_{p_idx}')
                    _define_bbox_mesh(stage, bp_path, b_min, b_max)
                    dst_protos.append(bp_path)
                dst_inst.CreatePrototypesRel().SetTargets(dst_protos)
                for attr_name in ('protoIndices', 'positions', 'orientations', 'scales', 'ids', 'invisibleIds'):
                    val = child.GetAttribute(attr_name).Get(Usd.TimeCode(frame))
                    if val is not None:
                        dst_inst.GetPrim().GetAttribute(attr_name).Set(val)
            else:
                bound = bbox_cache.ComputeWorldBound(child).ComputeAlignedRange()
                if bound.IsEmpty():
                    continue
                _define_bbox_mesh(stage, proxy_path.AppendChild(f'Box_{box_idx}'), bound.GetMin(), bound.GetMax())
                box_idx += 1


def _normalize_storm_lights(stage, session, frame):
    import math
    from pxr import Sdf, Usd, UsdLux
    lights = []
    max_eff = 0.0
    for prim in iter_scene_and_prototype_prims(stage):
        if prim.GetPath().HasPrefix(Sdf.Path('/Render/DefaultLights')):
            continue
        is_light = 'Light' in prim.GetTypeName() or (hasattr(UsdLux, 'LightAPI') and prim.HasAPI(UsdLux.LightAPI))
        if not is_light:
            continue
        int_attr = prim.GetAttribute('inputs:intensity') or prim.GetAttribute('intensity')
        if not int_attr or not int_attr.IsValid():
            continue
        val = int_attr.Get(Usd.TimeCode(frame))
        if val is None or not isinstance(val, (int, float)) or val <= 0.0:
            continue
        exp_attr = prim.GetAttribute('inputs:exposure') or prim.GetAttribute('exposure')
        exp = float(exp_attr.Get(Usd.TimeCode(frame)) or 0.0) if (exp_attr and exp_attr.IsValid()) else 0.0
        eff = float(val) * (2.0 ** max(-20.0, min(20.0, exp)))
        lights.append((prim, int_attr.GetName(), float(val)))
        if eff > max_eff:
            max_eff = eff
    if max_eff <= 10.0 or not lights:
        return
    # Scale physical/RTX-range intensities (e.g. 1000-3000) into Storm's un-tonemapped [0..2] range.
    scale = 2.0 / max_eff
    with Usd.EditContext(stage, session):
        for prim, attr_name, orig_val in lights:
            if not prim.IsInPrototype():
                prim.GetAttribute(attr_name).Set(orig_val * scale)


def _storm_shader_failure_paths(error, known_paths):
    """Return prims named by Storm's recoverable draw-batch diagnostics."""
    paths = set()
    for diagnostic in error.args:
        message = getattr(diagnostic, 'commentary', '')
        function = getattr(diagnostic, 'sourceFunction', '')
        match = re.fullmatch(r'Failed to compile shader for prim (/[^s]+?).?', message.strip())
        if match and 'HdSt_DrawBatch::_GetDrawingProgram' in function:
            paths.add(match.group(1))
        elif (('HdSt_DrawBatch::_GetDrawingProgram' in function
               and 'Failed to compile with the invalid/fallback material network shader.' in message)
              or ('HdSt_' in function and 'DrawBatch::' in function
                  and 'program.IsValid()' in message and 'verification' in message.lower())):
            continue
        else:
            return None
    return paths if paths or (known_paths and error.args) else None


class Viewport:
    def __init__(self):
        from PySide6 import QtCore, QtGui, QtOpenGL
        from OpenGL import GL
        from pxr import UsdImagingGL, Glf
        self.QtCore, self.QtGui, self.QtOpenGL, self.GL = QtCore, QtGui, QtOpenGL, GL
        self.app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(['Sublayer USD Worker'])
        fmt = QtGui.QSurfaceFormat()
        fmt.setVersion(4, 5)
        fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
        fmt.setDepthBufferSize(24)
        self.surface = QtGui.QOffscreenSurface()
        self.surface.setFormat(fmt)
        self.surface.create()
        self.context = QtGui.QOpenGLContext()
        self.context.setFormat(fmt)
        if not self.context.create() or not self.context.makeCurrent(self.surface):
            raise RuntimeError('Unable to create the OpenGL context required by Hydra')
        # Modern OpenUSD initializes GL dispatch from the current context.
        self.gpu = GL.glGetString(GL.GL_RENDERER).decode('utf-8', errors='replace')
        self.gl_version = GL.glGetString(GL.GL_VERSION).decode('utf-8', errors='replace')
        self.plugins = [{'id': str(p), 'name': UsdImagingGL.Engine.GetRendererDisplayName(p),
                         'support': 'discovered; validated when selected'}
                        for p in UsdImagingGL.Engine.GetRendererPlugins()]
        self.engine = None
        self.renderer = None
        self.stage = None
        self.path = None
        self.fbo = None
        self.size = None
        self.texture_diagnostics = None
        self.texture_frame = None
        self.bounds = None
        self.bounds_frame = None
        self.graph_stages = []
        self.graph_stats = None
        self.auto_preview = None
        self.auto_preview_mode = None
        self.render_stage_id = None
        self.storm_shader_paths = {}
        self.selection_resolver = None
        self.has_scene_lights = None
        self.has_lighting_node = False
        self._normalized_lights_key = None
        self.renderer_capabilities = None
        self.stage_cache = {}
        self.current_graph = None
        self.pending_groom_graph = None
        self.pending_groom_frame = None
        self.prepared_hair_node_id = None
        self.camera_anchor_translation = None
        self._last_orbit_pivot_seq = 0

    def render_output(self, request):
        import numpy as np
        import os
        import tempfile
        from pathlib import Path
        from output_writer import (
            compute_sequence_upsert_plan,
            normals_from_depth,
            write_exr,
        )

        settings = request.get('outputSettings') or {}
        name = str(settings.get('name') or 'render').strip() or 'render'
        directory = str(settings.get('directory') or '').strip()
        if not directory:
            raise ValueError('Output directory cannot be empty')
        fmt = str(settings.get('format') or 'png').lower()
        if fmt not in ('png', 'jpg', 'exr'):
            raise ValueError(f'Unsupported output format: {fmt}')
        mode = str(settings.get('mode') or 'single').lower()
        if mode not in ('single', 'sequence'):
            raise ValueError(f'Unsupported output mode: {mode}')
        width = int(settings.get('width') or request.get('width') or 1920)
        height = int(settings.get('height') or request.get('height') or 1080)
        jpg_quality = max(1, min(100, int(settings.get('jpgQuality') or 92)))
        exr_passes = list(settings.get('exrPasses') or ['color'])
        upsert_sequence = bool(settings.get('upsertSequence', True))

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        if mode == 'single':
            fnum = float(request.get('frame', 1.0))
            target_path = str(out_dir / f'{name}.{fmt}')
            is_update = os.path.exists(target_path)
            tasks = [(fnum, target_path, is_update)]
            frames_preserved = []
        else:
            frame_start = int(settings.get('frameStart') if settings.get('frameStart') is not None else 1)
            frame_end = int(settings.get('frameEnd') if settings.get('frameEnd') is not None else 100)
            frame_step = max(1, int(settings.get('frameStep') or 1))
            padding = max(1, min(8, int(settings.get('framePadding') or 4)))
            tasks, frames_preserved = compute_sequence_upsert_plan(
                out_dir, name, fmt, frame_start, frame_end, frame_step, padding, upsert_sequence
            )

        files_written = []
        frames_created = []
        frames_updated = []

        for fnum, target_path, is_update in tasks:
            frame_req = dict(request)
            if isinstance(request.get('camera'), dict):
                for ck, cv in request['camera'].items():
                    if ck not in frame_req:
                        frame_req[ck] = cv
            frame_req['frame'] = float(fnum)
            frame_req['width'] = width
            frame_req['height'] = height
            frame_req['interactive'] = False
            frame_req['pick'] = None
            samples = max(1, int(settings.get('samples') or request.get('samples') or 64))
            frame_req['samples'] = samples
            self.render(frame_req, preview=False)

            if fmt in ('png', 'jpg'):
                image = self.fbo.toImage()
                target = Path(target_path)
                fd, tmp_path = tempfile.mkstemp(prefix=f'.{target.stem}_', suffix=f'.{fmt}', dir=str(target.parent))
                os.close(fd)
                try:
                    qt_fmt = 'PNG' if fmt == 'png' else 'JPG'
                    quality = -1 if fmt == 'png' else jpg_quality
                    if not image.save(tmp_path, qt_fmt, quality):
                        raise RuntimeError(f'Failed to encode {qt_fmt} output')
                    os.replace(tmp_path, target)
                except Exception:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
            else:
                # EXR multi-pass output
                channels = {}
                if 'color' in exr_passes or not exr_passes:
                    image = self.fbo.toImage().convertToFormat(self.QtGui.QImage.Format.Format_RGBA8888)
                    ptr = image.constBits()
                    rgba = np.frombuffer(ptr, dtype=np.uint8, count=width * height * 4).reshape((height, width, 4))
                    rgba_f = rgba.astype(np.float32) / 255.0
                    channels['R'] = rgba_f[:, :, 0]
                    channels['G'] = rgba_f[:, :, 1]
                    channels['B'] = rgba_f[:, :, 2]
                    channels['A'] = rgba_f[:, :, 3]
                if 'depth' in exr_passes or 'normal' in exr_passes:
                    from OpenGL import GL
                    self.fbo.bind()
                    depth_buf = GL.glReadPixels(0, 0, width, height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
                    self.fbo.release()
                    depth_arr = np.frombuffer(depth_buf, dtype=np.float32).reshape((height, width))
                    depth_arr = np.flipud(depth_arr).copy()
                    if 'depth' in exr_passes:
                        channels['depth.Z'] = depth_arr
                    if 'normal' in exr_passes:
                        nx, ny, nz = normals_from_depth(depth_arr)
                        channels['normal.X'] = nx
                        channels['normal.Y'] = ny
                        channels['normal.Z'] = nz
                write_exr(target_path, width, height, channels)

            files_written.append(target_path)
            if is_update:
                frames_updated.append(fnum)
            else:
                frames_created.append(fnum)

        return {
            'filesWritten': files_written,
            'framesCreated': frames_created,
            'framesUpdated': frames_updated,
            'framesPreserved': frames_preserved,
            'format': fmt,
            'passes': exr_passes if fmt == 'exr' else ['color'],
        }

    def render(self, request, *, preview=True, omit_bounds_lights=True):
        from pxr import Usd, UsdGeom, UsdImagingGL, Gf, Glf, CameraUtil, UsdLux, Sdf, Plug, Tf, UsdVol
        started = time.perf_counter()
        width = int(finite_number(request.get('width', 960), 'width', 64, 4096))
        height = int(finite_number(request.get('height', 640), 'height', 64, 4096))
        yaw = math.radians(finite_number(request.get('yaw', 35), 'yaw', -36000, 36000))
        pitch = math.radians(finite_number(request.get('pitch', 20), 'pitch', -90, 90))
        zoom = finite_number(request.get('zoom', 1), 'zoom', 0.001, 100)
        pan_x = finite_number(request.get('panX', 0), 'panX', -100, 100)
        pan_y = finite_number(request.get('panY', 0), 'panY', -100, 100)
        projection = str(request.get('projection') or 'perspective')
        if projection not in ('perspective', 'orthographic'):
            raise ValueError('Camera projection must be perspective or orthographic')
        is_ortho = projection == 'orthographic'
        materials = request.get('materials', 'auto')
        if materials not in ('auto', 'scene', 'solid'):
            raise ValueError('Material preview must be auto, scene, or solid')
        draw_mode = request.get('drawMode', 'shaded')
        if draw_mode not in ('shaded', 'solid', 'wireframe', 'points', 'bounds'):
            draw_mode = 'shaded'
        bounds_mode = draw_mode == 'bounds'
        preview = preview and request.get('preparedPreview') is not False
        preview_bounds = bounds_mode and preview
        if draw_mode != 'shaded':
            materials = 'solid'
        interactive = request.get('interactive', False)
        if not isinstance(interactive, bool):
            raise ValueError('interactive must be a boolean')
        path = request.get('path')
        graph = request.get('graph')
        graph_key=request.get('graphKey')
        if graph_key:
            if not isinstance(graph_key,str) or len(graph_key)>100:raise ValueError('Invalid render graph handle')
            if not hasattr(self,'render_graphs'):self.render_graphs={}
            if graph:
                if isinstance(graph,str):graph=json.loads(graph)
                if len(self.render_graphs)>=8 and graph_key not in self.render_graphs:self.render_graphs.pop(next(iter(self.render_graphs)))
                self.render_graphs[graph_key]=graph
            else:
                graph=self.render_graphs.get(graph_key)
                if graph is None:raise ValueError('Unknown render graph handle; register graph again')
        elif graph:
            if isinstance(graph, str):
                graph = json.loads(graph)
        graph = usd_graph.resolve_scene_parameters(graph, request.get('frame', 0.0))
        evaluation_graph = graph
        omitted_lights = False
        if graph:
            def evaluation_path(spec):
                return 'graph:' + usd_graph.graph_digest(spec) + usd_graph.animation_environment_revision(spec) + (':bounds' if preview_bounds else '')
            if preview:
                evaluation_graph, omitted_lights = _viewport_evaluation_graph(graph, preview_bounds, omit_lights=omit_bounds_lights)
            path = evaluation_path(evaluation_graph)
            if omitted_lights:
                # Check the geometry stage before omitting light creation. A source may
                # already use that namespace for geometry, including a light target path.
                cached = self.stage_cache.get(path)
                base = self.stage if self.path == path else cached[0] if cached else None
                light_scope = '/Scene/Lights'
                visibility_paths = [request.get('isolatedPrim'), *(request.get('hiddenPrims') or [])]
                if ((base is not None and base.GetPrimAtPath(light_scope))
                        or any(isinstance(p, str) and (p == light_scope or p.startswith(light_scope + '/')) for p in visibility_paths)):
                    evaluation_graph, omitted_lights = _viewport_evaluation_graph(graph, preview_bounds)
                    path = evaluation_path(evaluation_graph)
        if not isinstance(path, str) or not path.strip():
            raise ValueError('A USD root layer path is required')
        renderer = request.get('renderer')
        storm_preview = preview and renderer == 'HdStormRendererPlugin'
        if renderer not in [p['id'] for p in self.plugins]:
            raise ValueError('Requested Hydra delegate is not installed; no fallback was used')
        if not self.context.makeCurrent(self.surface):
            raise RuntimeError('Lost OpenGL context')
        engine_params=UsdImagingGL.Engine.Parameters()
        engine_params.rendererPluginId=renderer
        if self.renderer != renderer:
            self.engine = None
            self.engine = UsdImagingGL.Engine(engine_params)
            if not self.engine.SetRendererPlugin(renderer):
                self.engine = None
                self.renderer = None
                raise RuntimeError(f'Hydra delegate {renderer} cannot run in this GPU context')
            self.renderer = renderer
            self.render_stage_id = None
            self.renderer_capabilities = {
                'aovs': [str(aov) for aov in self.engine.GetRendererAovs()],
                'pause': self.engine.IsPauseRendererSupported(),
                'stop': self.engine.IsStopRendererSupported(),
                'featureParity': 'not inferred; renderer-specific schema/material support requires verification',
            }
            self.path = None
        if request.get('reload'):
            self.stage_cache.clear()
        editable_hair_id = editable_hair_node_id(graph, request.get('activeHairNodeId'))
        if request.get('prepareHairSession') is False and not request.get('hairBrush'):
            editable_hair_id = None
        needs_hair_session = editable_hair_id is not None and editable_hair_id != self.prepared_hair_node_id
        stage_changed = self.path != path or bool(request.get('reload')) or needs_hair_session
        groom_committed = (
            stage_changed and self.path is not None and not needs_hair_session and not request.get('reload')
            and self.pending_groom_graph == (graph, request.get('cameraSession'), request.get('frame'))
        )
        groom_frame = self.pending_groom_frame
        if stage_changed:
            self.pending_groom_graph = None
            self.pending_groom_frame = None
        transform_only_node = None
        pose_only = None
        groom_only = None
        facial_only = None
        if stage_changed and not bounds_mode and not getattr(self, 'bounds_mode', False) and not groom_committed and not needs_hair_session and graph and self.stage is not None and self.current_graph is not None and not request.get('reload') and self.renderer == renderer:
            transform_only_node = _transform_only_node(self.current_graph, graph, self.live_transforms)
            if transform_only_node is None:
                from usd_graph import pose_only_node as _pose_only_node, groom_xform_only_changes as _groom_xform_only
                pose_only = _pose_only_node(self.current_graph, graph, getattr(self, 'live_poses', {}))
                if pose_only is None:
                    groom_only = _groom_xform_only(self.current_graph, graph, getattr(self, 'live_grooms', {}))
            if transform_only_node is None and pose_only is None and groom_only is None:
                def _strip_facial_g(g):
                    out = {k: v for k, v in g.items() if k != 'nodes'}
                    nodes = []
                    for n in g.get('nodes') or []:
                        if isinstance(n, dict) and n.get('operation') == 'hair':
                            h = n.get('hair')
                            if isinstance(h, dict):
                                nh = {k: v for k, v in h.items() if k not in ('eyebrow', 'eyelash', 'hairLocks')}
                                nodes.append({**n, 'hair': nh})
                            else:
                                nodes.append({k: v for k, v in n.items() if k != 'hair'})
                        else:
                            nodes.append(n)
                    out['nodes'] = nodes
                    return out
                from usd_graph import has_guided_strands
                if (not has_guided_strands(graph)
                        and _strip_facial_g(self.current_graph) == _strip_facial_g(graph)):
                    old_by = {n.get('id'): n for n in (self.current_graph.get('nodes') or []) if isinstance(n, dict)}
                    changed_h = []
                    for n in graph.get('nodes') or []:
                        if isinstance(n, dict) and n.get('operation') == 'hair':
                            oh = (old_by.get(n.get('id')) or {}).get('hair') or {}
                            nh = n.get('hair') or {}
                            if oh.get('eyebrow') != nh.get('eyebrow') or oh.get('eyelash') != nh.get('eyelash') or oh.get('hairLocks') != nh.get('hairLocks'):
                                changed_h.append(nh)
                    if changed_h and sum(n.get('operation') == 'hair' for n in graph.get('nodes', []) if isinstance(n, dict)) == 1:
                        root = self.stage.GetPrimAtPath('/Scene')
                        if (not root or not any(c.GetName().startswith('HairLocks_Groom_') for c in root.GetChildren())) and not __import__('usd_graph').has_foreign_hair_lock_scope(self.stage, self.current_graph):
                            facial_only = changed_h
        if groom_committed:
            self.path = path
            self.current_graph = graph
            self.outline_key = json.dumps(graph, sort_keys=True)
            if (groom_frame is not None and groom_frame[0] == groom_frame_view(request)
                    and not request.get('pick') and not request.get('hairBrush')):
                return {
                    **groom_frame[1], 'updateKind': 'groom-commit', 'interactive': interactive,
                    'renderMs': 0.0, 'captureMs': 0.0,
                    'totalMs': round((time.perf_counter() - started) * 1000, 2),
                }
        elif transform_only_node is not None:
            from usd_graph import apply_live_transform_node as _apply_live_transform_node
            # The stage is mutable and can no longer serve its previous cache key.
            self.stage_cache.pop(self.path, None)
            _apply_live_transform_node(transform_only_node, self.live_transforms[transform_only_node['id']])
            if self.auto_preview is not None and self.auto_preview[0] != self.stage:
                self.auto_preview = None
            self.path = path
            self.current_graph = copy.deepcopy(graph)
            self.outline_key = json.dumps(graph, sort_keys=True)
        elif pose_only is not None and __import__('pose_node').update_live_pose(pose_only, self.live_poses[pose_only['id']]):
            __import__('usd_graph').update_rigid_character_attachments(self.stage)
            __import__('usd_graph').update_surface_bound_hair(self.stage, request.get('frame', 0.0))
            self.stage_cache.pop(self.path, None)
            self._pose_time_bump = 1e-4 if not getattr(self, '_pose_time_bump', 0.0) else 0.0
            if self.auto_preview is not None and self.auto_preview[0] != self.stage:
                self.auto_preview = None
            self.path = path
            self.current_graph = graph
        elif groom_only is not None:
            from usd_graph import apply_live_groom_xforms as _apply_live_groom_xforms
            self.stage_cache.pop(self.path, None)
            _apply_live_groom_xforms(groom_only, self.live_grooms)
            if self.auto_preview is not None and self.auto_preview[0] != self.stage:
                self.auto_preview = None
            self.path = path
            self.current_graph = copy.deepcopy(graph)
            self.outline_key = json.dumps(graph, sort_keys=True)
        elif facial_only is not None:
            from pxr import Sdf, Usd
            from eyebrow_node import apply_eyebrow, apply_eyelash, apply_hair_locks
            self.stage_cache.pop(self.path, None)
            sess = self.stage.GetSessionLayer()
            prev_layer = getattr(self, '_facial_overlay_layer', None)
            if prev_layer is not None and prev_layer.identifier in sess.subLayerPaths:
                sess.subLayerPaths.remove(prev_layer.identifier)
            new_layer = Sdf.Layer.CreateAnonymous('facial_groom_live.usda')
            self._facial_overlay_layer = new_layer
            sess.subLayerPaths.insert(0, new_layer.identifier)
            with Usd.EditContext(self.stage, new_layer):
                for scope_path in ('/Scene/Eyebrow_Groom', '/Scene/Eyelash_Groom', '/Scene/HairLocks_Groom'):
                    sc = self.stage.GetPrimAtPath(scope_path)
                    if sc and sc.IsValid():
                        for ch in sc.GetChildren():
                            if ch.IsA(UsdGeom.BasisCurves):
                                self.stage.OverridePrim(ch.GetPath()).SetActive(False)
                for nh in facial_only:
                    brow_cfg = nh.get('eyebrow')
                    if isinstance(brow_cfg, dict) and len(brow_cfg.get('points') or []) >= 2:
                        apply_eyebrow(self.stage, brow_cfg)
                    lash_cfg = nh.get('eyelash')
                    if isinstance(lash_cfg, dict) and (len(lash_cfg.get('upperPoints') or []) >= 2 or len(lash_cfg.get('lowerPoints') or []) >= 2):
                        apply_eyelash(self.stage, lash_cfg)
                    locks_cfg = nh.get('hairLocks')
                    if isinstance(locks_cfg, list) and locks_cfg:
                        apply_hair_locks(self.stage, locks_cfg, time_code=Usd.TimeCode(float(request.get('frame', 0))))
            if self.auto_preview is not None and self.auto_preview[0] != self.stage:
                self.auto_preview = None
            self.path = path
            self.current_graph = copy.deepcopy(graph)
            self.outline_key = json.dumps(graph, sort_keys=True)
        elif stage_changed:
            cached = self.stage_cache.get(path) if preview and not request.get('reload') and editable_hair_id is None else None
            dependencies_changed = False
            if cached is not None:
                revisions = cached[-1]
                current_revisions = usd_graph.preview_dependency_revisions(extra_paths=(item[0] for item in revisions))
                dependencies_changed = revisions != current_revisions
                if dependencies_changed:
                    usd_graph.reload_changed_preview_layers(revisions, current_revisions)
                    self.stage_cache.pop(path)
                    cached = None
            if cached is not None:
                stage, self.graph_stages, self.graph_stats, self.outline_key, self.has_scene_lights, self.live_transforms, self.live_poses, self.live_grooms, _ = cached
            else:
                self.live_transforms = {}
                self.live_poses = {}
                self.live_grooms = {}
                private_hair_preview = False
                if graph:
                    import usd_graph as _ug
                    _prev_manual = getattr(_ug, '_INTERACTIVE_MANUAL_SIM', False)
                    _ug._INTERACTIVE_MANUAL_SIM = True
                    try:
                        stage, self.graph_stages, self.graph_stats = compile_graph(
                            evaluation_graph, request.get('reload', False) or dependencies_changed, live_transforms=self.live_transforms,
                            live_poses=self.live_poses, live_grooms=self.live_grooms,
                            interactive_hair=editable_hair_id is not None, bounds_preview=preview_bounds,
                            reload_node_id=None if dependencies_changed else request.get('reloadNodeId'),
                        )
                    finally:
                        _ug._INTERACTIVE_MANUAL_SIM = _prev_manual
                    preview = open_hair_preview_stage(stage, graph)
                    private_hair_preview = preview != stage
                    if private_hair_preview:
                        self.graph_stages.append(stage)
                        stage = preview
                    self.outline_key = json.dumps(graph, sort_keys=True)
                else:
                    stage = Usd.Stage.Open(path)
                    self.graph_stages, self.graph_stats = [], None
                    self.outline_key = None
                if stage is None:
                    raise RuntimeError('Unable to open USD stage')
                if omitted_lights and stage.GetPrimAtPath('/Scene/Lights'):
                    return self.render(request, preview=preview, omit_bounds_lights=False)
                if (request.get('reload') or dependencies_changed) and not graph:
                    stage.Reload()
                self.has_scene_lights = None
                if preview and editable_hair_id is None:
                    if len(self.stage_cache) >= 4:
                        self.stage_cache.pop(next(iter(self.stage_cache)))
                    revisions = usd_graph.preview_dependency_revisions(evaluation_graph, stage, [path] if not graph else ())
                    self.stage_cache[path] = (stage, self.graph_stages, self.graph_stats, self.outline_key, None, self.live_transforms, self.live_poses, self.live_grooms, revisions)
            self.stage, self.path = stage, path
            self.prepared_hair_node_id = editable_hair_id
            self.current_graph = copy.deepcopy(graph) if graph else None
            if self.selection_resolver is not None:self.selection_resolver.close()
            self.selection_resolver=ViewportSelection(stage)
            self.texture_diagnostics = None
            self.auto_preview = None
            self.bounds = None
            self._normalized_lights_key = None
        if graph != self.current_graph:
            self.current_graph = copy.deepcopy(graph)
        self.outline_key = json.dumps(graph, sort_keys=True) if graph else None
        self.bounds_mode = bounds_mode
        stage = self.stage
        frame = finite_number(request.get('frame', stage.GetStartTimeCode()), 'frame', -1e12, 1e12)
        live_pose = request.get('livePose')
        live_pose_bones = None
        if isinstance(live_pose, dict) and stage is not None:
            lp_node = live_pose.get('nodeId')
            lp_entry = live_pose.get('entryId')
            lp_skel = live_pose.get('skeletonPath')
            lp_idx = live_pose.get('jointIndex')
            lp_base = live_pose.get('baseRotation')
            lp_off = live_pose.get('rotationOffset')
            targets = getattr(self, 'live_poses', {}).get(lp_node) if lp_node else None
            if (
                targets
                and isinstance(lp_idx, int)
                and isinstance(lp_base, list) and len(lp_base) == 4
                and isinstance(lp_off, list) and len(lp_off) == 3
            ):
                for _row_id, t_entry_id, t_skel_path, output in targets:
                    if t_entry_id == lp_entry and t_skel_path == lp_skel:
                        from pxr import UsdShade, UsdSkel, Vt
                        rot_attr = output.GetRotationsAttr()
                        rots = list(rot_attr.Get() or [])
                        if 0 <= lp_idx < len(rots):
                            base = Gf.Rotation(Gf.Quatd(float(lp_base[0]), Gf.Vec3d(float(lp_base[1]), float(lp_base[2]), float(lp_base[3]))))
                            offset = (
                                Gf.Rotation(Gf.Vec3d(1, 0, 0), float(lp_off[0]))
                                * Gf.Rotation(Gf.Vec3d(0, 1, 0), float(lp_off[1]))
                                * Gf.Rotation(Gf.Vec3d(0, 0, 1), float(lp_off[2]))
                            )
                            qd = (offset * base).GetQuat()
                            im = qd.GetImaginary()
                            rots[lp_idx] = Gf.Quatf(float(qd.GetReal()), float(im[0]), float(im[1]), float(im[2]))
                            rot_arr = Vt.QuatfArray(rots)
                            rot_attr.Clear()
                            rot_attr.Set(rot_arr)
                            rot_attr.Set(rot_arr, Usd.TimeCode(frame))
                            rot_attr.Set(rot_arr, Usd.TimeCode(frame + 1e-4))
                            import pose_node as _pn
                            _pn.apply_body_riglogic_to_anim(output, stage.GetPrimAtPath(lp_skel), frame)
                            self._pose_time_bump = 1e-4 if not getattr(self, '_pose_time_bump', 0.0) else 0.0
                            self.stage_cache.pop(self.path, None)
                            skel_prim = stage.GetPrimAtPath(lp_skel)
                            if skel_prim and skel_prim.IsValid():
                                cache_key = (stage, lp_skel)
                                if getattr(self, '_pose_skel_cache_key', None) != cache_key:
                                    sc = UsdSkel.Cache()
                                    curr = skel_prim
                                    while curr and curr.IsValid() and not curr.IsA(UsdSkel.Root):
                                        curr = curr.GetParent()
                                    bound_meshes = []
                                    if curr and curr.IsValid() and curr.IsA(UsdSkel.Root):
                                        sc.Populate(UsdSkel.Root(curr), Usd.PrimDefaultPredicate)
                                        target_skel_path = skel_prim.GetPath()
                                        for binding in sc.ComputeSkelBindings(UsdSkel.Root(curr), Usd.PrimDefaultPredicate):
                                            if binding.GetSkeleton().GetPath() == target_skel_path:
                                                for skq in binding.GetSkinningTargets():
                                                    mp = skq.GetPrim()
                                                    if mp and mp.IsValid() and mp.IsA(UsdGeom.Mesh):
                                                        m = UsdGeom.Mesh(mp)
                                                        rest_pts = m.GetPointsAttr().Get(frame)
                                                        fvc = m.GetFaceVertexCountsAttr().Get(frame)
                                                        fvi = m.GetFaceVertexIndicesAttr().Get(frame)
                                                        if rest_pts is not None and len(rest_pts) > 0 and fvc is not None and fvi is not None:
                                                            mat_prim, _ = UsdShade.MaterialBindingAPI(mp).ComputeBoundMaterial()
                                                            bound_meshes.append((mp.GetPath(), skq, rest_pts, fvc, fvi, mat_prim.GetPath() if mat_prim else None))
                                    self._pose_skel_cache = sc
                                    self._pose_skel_query = sc.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                                    self._pose_bound_meshes = bound_meshes
                                    self._pose_skel_cache_key = cache_key
                                sq = getattr(self, '_pose_skel_query', None)
                                if sq:
                                    xc = UsdGeom.XformCache(frame)
                                    w = xc.GetLocalToWorldTransform(skel_prim)
                                    wmats = [m * w for m in sq.ComputeJointSkelTransforms(frame)]
                                    live_pose_bones = {
                                        'worldPoints': [list(wm.ExtractTranslation()) for wm in wmats],
                                        'worldAxes': [
                                            [
                                                list(wm.TransformDir(Gf.Vec3d(1, 0, 0)).GetNormalized()),
                                                list(wm.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()),
                                                list(wm.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()),
                                            ]
                                            for wm in wmats
                                        ],
                                    }
                                    bound_meshes = getattr(self, '_pose_bound_meshes', [])
                                    if bound_meshes:
                                        skin_layer = getattr(self, '_pose_skin_layer', None)
                                        if skin_layer is None:
                                            skin_layer = Sdf.Layer.CreateAnonymous('orchflow_pose_live_skin.usda')
                                            self._pose_skin_layer = skin_layer
                                        sess = stage.GetSessionLayer()
                                        if skin_layer.identifier not in sess.subLayerPaths:
                                            sess.subLayerPaths.insert(0, skin_layer.identifier)
                                        skin_xforms = sq.ComputeSkinningTransforms(Usd.TimeCode(frame))
                                        first_setup = not getattr(self, '_pose_skin_active', False)
                                        with Usd.EditContext(stage, skin_layer):
                                            if first_setup:
                                                skin_layer.Clear()
                                                UsdGeom.Xform.Define(stage, '/__OrchFlowPoseProxy')
                                            for idx_m, (mpath, skq, rest_pts, fvc, fvi, mat_path) in enumerate(bound_meshes):
                                                pts = Vt.Vec3fArray(rest_pts)
                                                if not skq.ComputeSkinnedPoints(skin_xforms, pts, Usd.TimeCode(frame)):
                                                    continue
                                                proxy_path = Sdf.Path(f'/__OrchFlowPoseProxy/m_{idx_m}')
                                                if first_setup:
                                                    UsdGeom.Imageable(stage.OverridePrim(mpath)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                                                    pm = UsdGeom.Mesh.Define(stage, proxy_path)
                                                    pm.CreateFaceVertexCountsAttr().Set(fvc)
                                                    pm.CreateFaceVertexIndicesAttr().Set(fvi)
                                                    pm.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
                                                    orig_p = stage.GetPrimAtPath(mpath)
                                                    if orig_p and orig_p.IsValid():
                                                        pm.AddTransformOp().Set(xc.GetLocalToWorldTransform(orig_p))
                                                    if mat_path:
                                                        mat_p = stage.GetPrimAtPath(mat_path)
                                                        if mat_p and mat_p.IsValid():
                                                            UsdShade.MaterialBindingAPI.Apply(pm.GetPrim()).Bind(UsdShade.Material(mat_p))
                                                else:
                                                    pm = UsdGeom.Mesh(stage.GetPrimAtPath(proxy_path))
                                                pm.CreatePointsAttr().Set(pts)
                                        self._pose_skin_active = True
                        break
        cloth_sim_step = request.get('clothSimStep')
        if isinstance(cloth_sim_step, dict) and cloth_sim_step.get('active') and stage is not None:
            active_graph = graph or self.current_graph
            if isinstance(active_graph, dict):
                import cache_edit as _ce
                sim_frame = int(round(float(frame)))
                origin_frame = cloth_sim_step.get('originFrame')
                reset_sim = bool(cloth_sim_step.get('reset', False))
                for n in active_graph.get('nodes') or []:
                    if n.get('operation') == 'cache_edit':
                        ce_cfg = n.get('cacheEdit')
                        if isinstance(ce_cfg, dict):
                            _ce.step_cloth_simulation(
                                stage,
                                ce_cfg,
                                sim_frame,
                                origin_frame=origin_frame,
                                reset=reset_sim,
                                session_id=cloth_sim_step.get('session'),
                            )
        if materials == 'solid':
            missing_assets = []
            shader_issues = []
            self.auto_preview = None
        else:
            if self.texture_diagnostics is None or self.texture_frame != frame:
                self.texture_diagnostics, self.shader_issues = audit_stage_shaders(stage, frame)
                self.texture_frame = frame
                self.auto_preview = None
            missing_assets = self.texture_diagnostics
            shader_issues = self.shader_issues
        fallback_materials=[]
        if materials=='scene' and shader_issues and not storm_preview:
            raise ValueError('Cannot render source materials: '+shader_issues[0]['reason']+' at '+shader_issues[0]['path']+'. Use Auto or Solid preview, or explicitly repair the original shader UV binding.')
        if (materials == 'auto' and (missing_assets or shader_issues)
                or materials == 'scene' and storm_preview and shader_issues):
            if self.auto_preview is None or self.auto_preview_mode != materials:
                fallback_assets = missing_assets if materials == 'auto' else []
                self.auto_preview = selective_material_preview(stage, fallback_assets, frame, shader_issues)
                self.auto_preview_mode = materials
            stage,preview_alive,fallback_materials=self.auto_preview
        scene_materials = materials != 'solid'
        material_mode='mixed' if fallback_materials else 'scene' if scene_materials else 'solid'
        stage_identity = (stage.GetRootLayer().identifier, stage.GetSessionLayer().identifier)
        stage_replaced = self.render_stage_id != stage_identity or request.get('reload')
        if stage_replaced:
            self.storm_shader_paths.clear()
            self.excluded_vdb_volumes = []
            if renderer == 'HdStormRendererPlugin':
                plugin = Plug.Registry().GetPluginWithName('hioOpenVDB')
                try:
                    vdb_available = bool(plugin and plugin.Load())
                except Tf.ErrorException:
                    vdb_available = False
                if not vdb_available:
                    self.excluded_vdb_volumes = [
                        prim.GetPath() for prim in stage.Traverse(Usd.TraverseInstanceProxies())
                        if prim.IsA(UsdVol.Volume) and any(
                            stage.GetPrimAtPath(field).IsA(UsdVol.OpenVDBAsset)
                            for field in UsdVol.Volume(prim).GetFieldPaths().values())
                    ]
        if stage_replaced and (self.render_stage_id is not None or self.excluded_vdb_volumes):
            engine_params.excludedPaths = self.excluded_vdb_volumes
            self.engine=None;self.engine=UsdImagingGL.Engine(engine_params)
            if not self.engine.SetRendererPlugin(renderer):raise RuntimeError('Unable to initialize selected delegate for material preview')
        self.render_stage_id = stage_identity
        if self.excluded_vdb_volumes and not preview:
            raise ValueError('Storm output cannot render OpenVDB volumes because its VDB plugin is unavailable. Use RTX Path Tracing for VDB output.')
        isolated_prim = request.get('isolatedPrim')
        hidden_prims = sorted(set(request.get('hiddenPrims') or []))
        if (stage_changed or isolated_prim != getattr(self, 'active_isolated_prim', None)
                or hidden_prims != getattr(self, 'active_hidden_prims', [])
                or self.path != path or request.get('reload')):
            apply_viewport_visibility(stage, isolated_prim, hidden_prims)
            self.active_isolated_prim = isolated_prim
            self.active_hidden_prims = hidden_prims
        # Camera framing is shared across node previews in canonical Y-up metres.
        # Only the first view or an explicit Frame all request fits the bounds.
        view_conversion=Gf.Matrix4d(1)
        comparison=request.get('comparison')
        if isinstance(comparison,str):comparison=json.loads(comparison)
        conversion=Gf.Matrix4d(1)
        if comparison:
            matrix=comparison.get('inverse')
            if not isinstance(matrix,list) or len(matrix)!=4 or any(not isinstance(row,list) or len(row)!=4 for row in matrix):raise ValueError('Invalid comparison conversion')
            conversion=Gf.Matrix4d(*[finite_number(value,'comparison matrix',-1e100,1e100) for row in matrix for value in row])
            if abs(conversion.GetDeterminant())<1e-100:raise ValueError('Singular comparison conversion')
            if comparison.get('handoff'):view_conversion=conversion
        else:
            rotation=Gf.Matrix4d(1)
            if UsdGeom.GetStageUpAxis(stage)==UsdGeom.Tokens.z:
                rotation.SetRotate(Gf.Rotation(Gf.Vec3d(1,0,0),-90))
            # Compiled graphs are already Y-up/metres. Only raw external
            # stages need a display conversion; never rescale graph geometry.
            if not graph:view_conversion=Gf.Matrix4d().SetScale(UsdGeom.GetStageMetersPerUnit(stage))*rotation
        fit_key=(request.get('cameraSession'),request.get('frameFit',0))
        target_prim = request.get('frameTarget')
        transform_target, cur_trans = transform_gizmo_translation(graph, request.get('transformGizmoNodeId'), request.get('transformEdit'))
        if not request.get('cameraSession') or getattr(self,'camera_fit_key',None)!=fit_key:
            reference=stage
            bounds_conversion=view_conversion
            if comparison:
                reference_path=comparison.get('path')
                if not isinstance(reference_path,str) or not os.path.isabs(reference_path):raise ValueError('Invalid comparison handoff path')
                reference=Usd.Stage.Open(reference_path)
                if not reference:raise ValueError('Comparison handoff could not be opened')
                bounds_conversion=conversion
            if target_prim:
                if not hasattr(self, 'scene_radius') or self.path != path or request.get('reload'):
                    visible_bounds = compute_visible_geometry_bounds(reference, Usd.TimeCode(frame))
                    scene_canonical = Gf.BBox3d(visible_bounds, bounds_conversion).ComputeAlignedRange()
                    self.scene_radius = 1.0 if scene_canonical.IsEmpty() else max(scene_canonical.GetSize().GetLength() * .5, .001)
                sel_range = compute_selection_bounds(reference, [target_prim], Usd.TimeCode(frame))
                if sel_range is not None and not sel_range.IsEmpty():
                    canonical=Gf.BBox3d(sel_range, bounds_conversion).ComputeAlignedRange()
                else:
                    visible_bounds = compute_visible_geometry_bounds(reference, Usd.TimeCode(frame))
                    canonical=Gf.BBox3d(visible_bounds, bounds_conversion).ComputeAlignedRange()
            else:
                visible_bounds = compute_visible_geometry_bounds(reference, Usd.TimeCode(frame))
                canonical=Gf.BBox3d(visible_bounds, bounds_conversion).ComputeAlignedRange()
                self.scene_radius = 1.0 if canonical.IsEmpty() else max(canonical.GetSize().GetLength() * .5, .001)
            self.camera_anchor=((Gf.Vec3d(0),1.0) if canonical.IsEmpty() else (canonical.GetMidpoint(),max(canonical.GetSize().GetLength()*.5,.001)))
            explicit_anchor = request.get('cameraAnchor')
            req_anchor_center = request.get('anchorCenter')
            req_anchor_radius = request.get('anchorRadius')
            if isinstance(explicit_anchor, dict):
                if req_anchor_center is None:
                    req_anchor_center = explicit_anchor.get('center')
                if req_anchor_radius is None:
                    req_anchor_radius = explicit_anchor.get('radius')
            if (
                not target_prim
                and isinstance(req_anchor_center, (list, tuple))
                and len(req_anchor_center) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in req_anchor_center)
                and isinstance(req_anchor_radius, (int, float))
                and math.isfinite(req_anchor_radius)
                and req_anchor_radius > 0
            ):
                self.camera_anchor = (
                    Gf.Vec3d(float(req_anchor_center[0]), float(req_anchor_center[1]), float(req_anchor_center[2])),
                    float(req_anchor_radius),
                )
            self.camera_fit_key=fit_key
            self.camera_anchor_translation = cur_trans
            self.camera_anchor_target = transform_target
        if request.get('forceAnchor'):
            explicit_anchor = request.get('cameraAnchor')
            fc = request.get('anchorCenter')
            fr = request.get('anchorRadius')
            if isinstance(explicit_anchor, dict):
                if fc is None:
                    fc = explicit_anchor.get('center')
                if fr is None:
                    fr = explicit_anchor.get('radius')
            if (
                isinstance(fc, (list, tuple))
                and len(fc) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in fc)
                and isinstance(fr, (int, float))
                and math.isfinite(fr)
                and fr > 0
            ):
                self.camera_anchor = (
                    Gf.Vec3d(float(fc[0]), float(fc[1]), float(fc[2])),
                    float(fr),
                )
                self._last_orbit_pivot_seq = request.get('orbitPivotSeq')
                self.camera_anchor_translation = cur_trans
                self.camera_anchor_target = transform_target
        center,radius=Gf.Vec3d(self.camera_anchor[0]),self.camera_anchor[1]
        req_up = str(request.get('upAxis', 'Y')).upper()
        if req_up == 'Z':
            forward = Gf.Vec3d(math.sin(yaw)*math.cos(pitch), -math.cos(yaw)*math.cos(pitch), math.sin(pitch))
            right = Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0.0)
        else:
            forward = Gf.Vec3d(math.sin(yaw)*math.cos(pitch), math.sin(pitch), math.cos(yaw)*math.cos(pitch))
            right = Gf.Vec3d(math.cos(yaw), 0.0, -math.sin(yaw))
        camera_up = Gf.Cross(forward, right).GetNormalized()
        aspect = width / height
        fov = max(5.0, min(170.0, float(request.get('fov') or 45.0)))
        half_fov = math.radians(22.5)
        sin_k = math.sin(math.atan(math.tan(half_fov) * min(aspect, 1)))
        camera_sync = None
        new_center = None
        orbit_seq = request.get('orbitPivotSeq')
        if orbit_seq and orbit_seq != self._last_orbit_pivot_seq:
            self._last_orbit_pivot_seq = orbit_seq
            orbit_target = request.get('orbitPivotTarget')
            orbit_point = request.get('orbitPivotPoint')
            if is_volume_pick(stage, orbit_target):
                pass
            elif (
                isinstance(orbit_point, (list, tuple))
                and len(orbit_point) == 3
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in orbit_point)
            ):
                new_center = Gf.Vec3d(float(orbit_point[0]), float(orbit_point[1]), float(orbit_point[2]))
            elif orbit_target:
                sel_range = compute_selection_bounds(stage, [orbit_target], Usd.TimeCode(frame))
                if sel_range is not None and not sel_range.IsEmpty():
                    new_center = Gf.BBox3d(sel_range, view_conversion).ComputeAlignedRange().GetMidpoint()
            if new_center is not None:
                self.camera_anchor_translation = cur_trans
                self.camera_anchor_target = transform_target
        elif transform_target != self.camera_anchor_target:
            self.camera_anchor_translation = cur_trans
            self.camera_anchor_target = transform_target
        elif cur_trans is not None and cur_trans != self.camera_anchor_translation:
            delta_t = Gf.Vec3d(*cur_trans) - Gf.Vec3d(*self.camera_anchor_translation)
            new_center = center + view_conversion.TransformDir(delta_t)
            self.camera_anchor_translation = cur_trans
        if new_center is not None:
            old_pivot = center + right * (pan_x * radius) + camera_up * (pan_y * radius)
            if is_ortho:
                delta_pivot = old_pivot - new_center
                pan_x = float(Gf.Dot(delta_pivot, right)) / radius
                pan_y = float(Gf.Dot(delta_pivot, camera_up)) / radius
            else:
                old_dist = (radius / sin_k) * 1.15 * zoom
                old_eye = old_pivot + forward * old_dist
                delta_eye = old_eye - new_center
                new_dist = max(1e-4, float(Gf.Dot(delta_eye, forward)))
                pan_x = float(Gf.Dot(delta_eye, right)) / radius
                pan_y = float(Gf.Dot(delta_eye, camera_up)) / radius
                zoom = new_dist / ((radius / sin_k) * 1.15)
            self.camera_anchor = (Gf.Vec3d(new_center), radius)
            center = Gf.Vec3d(new_center)
            camera_sync = {'panX': pan_x, 'panY': pan_y, 'zoom': zoom}
        center += right * (pan_x * radius) + camera_up * (pan_y * radius)
        fit_distance = radius / sin_k * 1.15
        distance = fit_distance * zoom
        ortho_half_height = max(1e-5, distance * math.tan(half_fov))
        ortho_half_width = ortho_half_height * aspect
        clip_radius = max(radius, getattr(self, 'scene_radius', radius))
        trans_reach = Gf.Vec3d(*cur_trans).GetLength() if cur_trans else 0.0
        eye_distance = max(distance, clip_radius * 4.0 + trans_reach * 2.0, 1.0) if is_ortho else distance
        eye = center + forward * eye_distance
        hair_brush = request.get('hairBrush')
        committed_groom_deltas = None
        committed_groom_node_id = None
        hair_stats = None
        hair_sim_ms = None
        groom_encode_ms = None
        if isinstance(hair_brush, dict) and isinstance(self.current_graph, dict):
            tid = hair_brush.get('nodeId') or request.get('activeHairNodeId') or self.current_graph.get('targetNodeId')
            hair_cfg = None
            for n in self.current_graph.get('nodes') or []:
                if n.get('id') == tid and n.get('operation') == 'hair':
                    hair_cfg = n.get('hair')
                    break
            if isinstance(hair_cfg, dict) and hair_cfg.get('simEnabled'):
                _here = globals().get('__file__')
                for _cand in (
                    os.environ.get('ORCHFLOW_WORKER_DIR'),
                    os.path.dirname(os.path.abspath(_here)) if _here else None,
                    os.path.join(os.getcwd(), 'worker'),
                    r'e:\CODINGPROJECTS\Rust\Sublayer\worker',
                ):
                    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
                        sys.path.insert(0, _cand)
                        break
                import hair_sim
                _query_fn = globals().get('_hair_query_matches')
                if _query_fn is None:
                    from usd_graph import _hair_query_matches as _query_fn
                inv_vc = view_conversion.GetInverse()
                s_eye = inv_vc.Transform(eye)
                s_fwd = inv_vc.TransformDir(-forward).GetNormalized()
                s_right = inv_vc.TransformDir(right).GetNormalized()
                s_up = inv_vc.TransformDir(camera_up).GetNormalized()
                s_ortho_hh = float(inv_vc.TransformDir(camera_up * ortho_half_height).GetLength())
                cam_basis = {
                    'origin': (float(s_eye[0]), float(s_eye[1]), float(s_eye[2])),
                    'forward': (float(s_fwd[0]), float(s_fwd[1]), float(s_fwd[2])),
                    'right': (float(s_right[0]), float(s_right[1]), float(s_right[2])),
                    'up': (float(s_up[0]), float(s_up[1]), float(s_up[2])),
                    'tan_half_fov': float(math.tan(math.radians(fov * 0.5))),
                    'aspect': float(aspect),
                    'orthographic': is_ortho,
                    'ortho_half_height': s_ortho_hh,
                }
                hair_stats = {'totalStrands': 0, 'guideStrands': 0, 'fullSolveStrands': 0}
                hair_started = time.perf_counter()
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    updates = hair_sim.step_hair_brush(
                        stage, hair_cfg, _query_fn, hair_brush, cam_basis, diagnostics=hair_stats,
                    )
                hair_sim_ms = (time.perf_counter() - hair_started) * 1000
                if updates:
                    self.pending_groom_graph = None
                    self.pending_groom_frame = None
                if bool(hair_brush.get('commitUsd')) and (updates or hair_brush.get('undoStroke')):
                    encode_started = time.perf_counter()
                    committed_groom_deltas = hair_sim.export_session_groom_deltas(
                        stage, hair_cfg, _query_fn, local_updates=updates, acknowledge=True,
                    )
                    groom_encode_ms = (time.perf_counter() - encode_started) * 1000
                    committed_groom_node_id = tid
                    expected_graph = graph_after_groom_commit(self.current_graph, tid, committed_groom_deltas)
                    if expected_graph is not None:
                        self.pending_groom_graph = (expected_graph, request.get('cameraSession'), request.get('frame'))
        inv_vc = view_conversion.GetInverse()
        s_eye = inv_vc.Transform(eye)
        s_fwd = inv_vc.TransformDir(-forward).GetNormalized()
        s_right = inv_vc.TransformDir(right).GetNormalized()
        s_up = inv_vc.TransformDir(camera_up).GetNormalized()
        s_ortho_hh = float(inv_vc.TransformDir(camera_up * ortho_half_height).GetLength())
        storm_cam_basis = {
            'origin': (float(s_eye[0]), float(s_eye[1]), float(s_eye[2])),
            'forward': (float(s_fwd[0]), float(s_fwd[1]), float(s_fwd[2])),
            'right': (float(s_right[0]), float(s_right[1]), float(s_right[2])),
            'up': (float(s_up[0]), float(s_up[1]), float(s_up[2])),
            'tan_half_fov': float(math.tan(math.radians(fov * 0.5))),
            'aspect': float(aspect),
            'orthographic': is_ortho,
            'ortho_half_height': s_ortho_hh,
        }
        cache_brush = request.get('cacheBrush')
        committed_cache_deltas = None
        committed_cache_masks = None
        committed_cache_layer_id = None
        committed_cache_node_id = None
        cache_sim_ms = None
        if isinstance(cache_brush, dict) and isinstance(self.current_graph, dict):
            ctid = cache_brush.get('nodeId') or request.get('activeCacheEditNodeId') or self.current_graph.get('targetNodeId')
            cache_cfg = None
            for n in self.current_graph.get('nodes') or []:
                if n.get('id') == ctid and n.get('operation') == 'cache_edit':
                    cache_cfg = n.get('cacheEdit')
                    break
            if isinstance(cache_cfg, dict):
                _here = globals().get('__file__')
                for _cand in (
                    os.environ.get('ORCHFLOW_WORKER_DIR'),
                    os.path.dirname(os.path.abspath(_here)) if _here else None,
                    os.path.join(os.getcwd(), 'worker'),
                    r'e:\CODINGPROJECTS\Rust\Sublayer\worker',
                ):
                    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
                        sys.path.insert(0, _cand)
                        break
                import cache_edit as _cache_edit
                cam_basis = storm_cam_basis
                c_started = time.perf_counter()
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    c_updates = _cache_edit.step_cache_brush(
                        stage, cache_cfg, cache_brush, cam_basis, frame=frame, write_usd=True, return_gpu=False,
                    )
                cache_sim_ms = (time.perf_counter() - c_started) * 1000
                if bool(cache_brush.get('commitUsd')) and (
                    c_updates
                    or cache_brush.get('undoStroke')
                    or cache_brush.get('clearMask')
                    or cache_brush.get('invertMask')
                    or str(cache_brush.get('tool', '')).endswith('mask')
                ):
                    committed_cache_layer_id, committed_cache_deltas, committed_cache_masks = (
                        _cache_edit.export_session_cache_deltas(stage, cache_cfg, frame=frame)
                    )
                    committed_cache_node_id = ctid
        show_cache_mask = bool(request.get('showCacheMask')) or (
            isinstance(cache_brush, dict) and str(cache_brush.get('tool', '')).lower() in ('mask', 'unmask')
        )
        if show_cache_mask and isinstance(self.current_graph, dict):
            from pxr import UsdShade, Vt
            ctid_m = (
                (cache_brush.get('nodeId') if isinstance(cache_brush, dict) else None)
                or request.get('activeCacheEditNodeId')
                or self.current_graph.get('targetNodeId')
            )
            mask_cfg = None
            for n in self.current_graph.get('nodes') or []:
                if n.get('id') == ctid_m and n.get('operation') == 'cache_edit':
                    mask_cfg = n.get('cacheEdit')
                    break
            if isinstance(mask_cfg, dict):
                _here = globals().get('__file__')
                for _cand in (
                    os.environ.get('ORCHFLOW_WORKER_DIR'),
                    os.path.dirname(os.path.abspath(_here)) if _here else None,
                    os.path.join(os.getcwd(), 'worker'),
                    r'e:\CODINGPROJECTS\Rust\Sublayer\worker',
                ):
                    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
                        sys.path.insert(0, _cand)
                        break
                import cache_edit as _cache_edit
                mask_colors = _cache_edit.get_cache_mask_vertex_colors(stage, mask_cfg, frame=frame)
                mask_layer = getattr(self, '_cache_mask_layer', None)
                if mask_layer is None:
                    mask_layer = Sdf.Layer.CreateAnonymous('cache_mask_overlay.usda')
                    self._cache_mask_layer = mask_layer
                sess_layer = stage.GetSessionLayer()
                if mask_layer.identifier not in list(sess_layer.subLayerPaths):
                    sess_layer.subLayerPaths.insert(0, mask_layer.identifier)
                mask_layer.Clear()
                if mask_colors:
                    with Usd.EditContext(stage, mask_layer):
                        mat_path = Sdf.Path('/__OrchFlowMaskPreviewMat')
                        mat = UsdShade.Material.Define(stage, mat_path)
                        surf = UsdShade.Shader.Define(stage, mat_path.AppendChild('PreviewSurface'))
                        surf.CreateIdAttr('UsdPreviewSurface')
                        surf.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.6)
                        reader = UsdShade.Shader.Define(stage, mat_path.AppendChild('DisplayColorReader'))
                        reader.CreateIdAttr('UsdPrimvarReader_float3')
                        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
                        reader.CreateInput('fallback', Sdf.ValueTypeNames.Float3).Set((0.65, 0.67, 0.70))
                        out_p = reader.CreateOutput('result', Sdf.ValueTypeNames.Float3)
                        surf.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(out_p)
                        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), 'surface')
                        for ppath, colors_np in mask_colors:
                            over_p = stage.OverridePrim(ppath)
                            mb = UsdShade.MaterialBindingAPI.Apply(over_p)
                            mb.Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                            for purpose in (UsdShade.Tokens.full, UsdShade.Tokens.preview):
                                mb.Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose=purpose)
                            UsdGeom.PrimvarsAPI(over_p).CreatePrimvar(
                                'displayColor', Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
                            ).Set(Vt.Vec3fArray.FromNumpy(colors_np))
                self._cache_mask_active = True
        elif getattr(self, '_cache_mask_active', False):
            mask_layer = getattr(self, '_cache_mask_layer', None)
            if mask_layer is not None:
                mask_layer.Clear()
            self._cache_mask_active = False
        pose_interacting = bool(request.get('poseInteracting'))
        if pose_interacting:
            mute_layer = getattr(self, '_pose_hair_mute_layer', None)
            if mute_layer is None:
                mute_layer = Sdf.Layer.CreateAnonymous('orchflow_pose_hair_mute.usda')
                self._pose_hair_mute_layer = mute_layer
            session = stage.GetSessionLayer()
            if mute_layer.identifier not in session.subLayerPaths:
                session.subLayerPaths.insert(0, mute_layer.identifier)
            if getattr(self, '_pose_hair_mute_stage', None) != stage or not getattr(self, '_pose_hair_muted', False):
                mute_layer.Clear()
                curve_paths = getattr(self, '_pose_hair_curve_paths', None)
                if getattr(self, '_pose_hair_mute_stage', None) != stage or curve_paths is None:
                    curve_paths = [
                        p.GetPath()
                        for p in stage.Traverse()
                        if not p.IsInstanceProxy() and p.IsA(UsdGeom.BasisCurves)
                    ]
                    self._pose_hair_curve_paths = curve_paths
                    self._pose_hair_mute_stage = stage
                if curve_paths:
                    with Usd.EditContext(stage, mute_layer):
                        for ppath in curve_paths:
                            UsdGeom.Imageable(stage.OverridePrim(ppath)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                self._pose_hair_muted = True
        else:
            if getattr(self, '_pose_hair_muted', False):
                mute_layer = getattr(self, '_pose_hair_mute_layer', None)
                if mute_layer is not None:
                    mute_layer.Clear()
                self._pose_hair_muted = False
            if getattr(self, '_pose_skin_active', False):
                skin_layer = getattr(self, '_pose_skin_layer', None)
                if skin_layer is not None:
                    skin_layer.Clear()
                self._pose_skin_active = False
        view = view_conversion * Gf.Matrix4d().SetLookAt(eye, center, camera_up)
        camera_transform = usd_graph.decompose_camera_transform(view.GetInverse(), stage, Usd.TimeCode(frame))
        frustum = Gf.Frustum()
        near_clip = max(1e-4, min(clip_radius * 0.001, eye_distance * 0.001))
        far_clip = max(eye_distance * 100.0, clip_radius * 100.0, trans_reach * 10.0, near_clip * 1000.0)
        if is_ortho:
            frustum.SetOrthographic(-ortho_half_width, ortho_half_width, -ortho_half_height, ortho_half_height, near_clip, far_clip)
        else:
            frustum.SetPerspective(fov, aspect, near_clip, far_clip)
        if self.size != (width, height):
            self.fbo = None
            self.depth_fbo = None
            fmt = self.QtOpenGL.QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(self.QtOpenGL.QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
            fmt.setSamples(8)
            self.fbo = self.QtOpenGL.QOpenGLFramebufferObject(width, height, fmt)
            if not self.fbo.isValid():
                fmt.setSamples(4)
                self.fbo = self.QtOpenGL.QOpenGLFramebufferObject(width, height, fmt)
            if not self.fbo.isValid():
                fmt.setSamples(0)
                self.fbo = self.QtOpenGL.QOpenGLFramebufferObject(width, height, fmt)
            if not self.fbo.isValid():
                raise RuntimeError('Unable to allocate viewport framebuffer')
            depth_fmt = self.QtOpenGL.QOpenGLFramebufferObjectFormat()
            depth_fmt.setAttachment(self.QtOpenGL.QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
            depth_fmt.setSamples(0)
            dfbo = self.QtOpenGL.QOpenGLFramebufferObject(width, height, depth_fmt)
            self.depth_fbo = dfbo if dfbo.isValid() else None
            self.size = (width, height)
        wireframe_overlay = bool(request.get('wireframeOverlay', False)) and draw_mode == 'wireframe'
        wf_fade_start = request.get('wireframeFadeStart')
        wf_fade_end = request.get('wireframeFadeEnd')
        self.fbo.bind()
        GL = self.GL
        GL.glViewport(0, 0, width, height)
        if wireframe_overlay:
            GL.glClearColor(0.0, 0.0, 0.0, 1.0)
        else:
            GL.glClearColor(0.055, 0.08, 0.09, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        engine = self.engine
        engine.SetCameraState(view, frustum.ComputeProjectionMatrix())
        engine.SetRenderViewport(Gf.Vec4d(0, 0, width, height))
        engine.SetRenderBufferSize(Gf.Vec2i(width, height))
        if materials == 'solid':
            has_scene_lights = False
            has_lighting_node = False
        else:
            has_lighting_node = False
            if isinstance(self.current_graph, dict):
                tgt = self.current_graph.get('targetNodeId')
                nmap = {n.get('id'): n for n in (self.current_graph.get('nodes') or []) if isinstance(n, dict) and n.get('id')}
                if tgt and tgt in nmap:
                    inc = {}
                    for e in (self.current_graph.get('edges') or []):
                        if isinstance(e, dict) and e.get('target') and e.get('source'):
                            inc.setdefault(e['target'], []).append(e['source'])
                    seen, stack = set(), [tgt]
                    while stack:
                        nid = stack.pop()
                        if nid in seen:
                            continue
                        seen.add(nid)
                        n = nmap.get(nid)
                        if not n:
                            continue
                        op = n.get('operation') or (n.get('data') or {}).get('operation')
                        if op in ('light', 'hdri'):
                            has_lighting_node = True
                            break
                        stack.extend(inc.get(nid, ()))
            self.has_lighting_node = has_lighting_node
            if self.has_scene_lights is None:
                self.has_scene_lights = has_lighting_node or any(
                    ('Light' in p.GetTypeName() or (hasattr(UsdLux, 'LightAPI') and p.HasAPI(UsdLux.LightAPI)))
                    and not p.GetPath().HasPrefix(Sdf.Path('/Render/DefaultLights'))
                    for p in iter_scene_and_prototype_prims(stage)
                )
                if self.path in self.stage_cache:
                    s, gs, gst, ok, _, *rest = self.stage_cache[self.path]
                    self.stage_cache[self.path] = (s, gs, gst, ok, self.has_scene_lights, *rest)
            has_scene_lights = self.has_scene_lights
        session = stage.GetSessionLayer()
        if not has_scene_lights:
            # 3-point studio rig matching Omniverse RTX's warm key + cool sky fill balance.
            inv_vc = view_conversion.GetInverse()
            key_dir = inv_vc.TransformDir(Gf.Vec3d(0.7, 1.0, 0.7)).GetNormalized()
            fill_dir = inv_vc.TransformDir(Gf.Vec3d(-0.8, 0.45, -0.75)).GetNormalized()
            key_light = Glf.SimpleLight()
            key_light.position = Gf.Vec4f(float(key_dir[0]), float(key_dir[1]), float(key_dir[2]), 0.0)
            key_light.ambient = Gf.Vec4f(0.18, 0.19, 0.21, 1.0)
            key_light.diffuse = Gf.Vec4f(1.05, 1.01, 0.95, 1.0)
            key_light.specular = Gf.Vec4f(0.85, 0.85, 0.85, 1.0)
            fill_light = Glf.SimpleLight()
            fill_light.position = Gf.Vec4f(float(fill_dir[0]), float(fill_dir[1]), float(fill_dir[2]), 0.0)
            fill_light.ambient = Gf.Vec4f(0.0, 0.0, 0.0, 1.0)
            fill_light.diffuse = Gf.Vec4f(0.38, 0.42, 0.50, 1.0)
            fill_light.specular = Gf.Vec4f(0.25, 0.28, 0.32, 1.0)
            mat = Glf.SimpleMaterial()
            mat.ambient = Gf.Vec4f(0.22, 0.22, 0.24, 1.0)
            mat.diffuse = Gf.Vec4f(0.88, 0.88, 0.88, 1.0)
            mat.specular = Gf.Vec4f(0.35, 0.35, 0.35, 1.0)
            mat.shininess = 32.0
            engine.SetLightingState([key_light, fill_light], mat, Gf.Vec4f(0.14, 0.15, 0.17, 1.0))
        else:
            def_prim = stage.GetPrimAtPath('/Render/DefaultLights')
            if def_prim and def_prim.IsValid():
                with Usd.EditContext(stage, session):
                    stage.RemovePrim(Sdf.Path('/Render/DefaultLights'))
            if not self.has_lighting_node and self._normalized_lights_key != (id(stage), frame):
                _normalize_storm_lights(stage, session, frame)
                self._normalized_lights_key = (id(stage), frame)
            engine.SetLightingState([], Glf.SimpleMaterial(), Gf.Vec4f(0.04, 0.04, 0.04, 1.0))
        purpose = request.get('purpose', 'render')
        if purpose not in ('render', 'proxy', 'both'):
            purpose = 'render'
        complexity_name = request.get('complexity', 'medium')
        complexity_map = {'low': 1.0, 'medium': 1.1, 'high': 1.25}
        draw_mode_map = {
            'shaded': UsdImagingGL.DrawMode.DRAW_SHADED_SMOOTH,
            'solid': UsdImagingGL.DrawMode.DRAW_SHADED_SMOOTH,
            'wireframe': UsdImagingGL.DrawMode.DRAW_WIREFRAME,
            'points': UsdImagingGL.DrawMode.DRAW_POINTS,
            'bounds': UsdImagingGL.DrawMode.DRAW_WIREFRAME,
        }
        proxy_key = (stage_identity, frame, isolated_prim, tuple(hidden_prims)) if bounds_mode else None
        mutable_geometry = bounds_mode and graph and any(
            n.get('operation') in ('hair', 'pose', 'character', 'cache_edit')
            for n in graph.get('nodes', [])
        )
        refresh_proxy = stage_changed or mutable_geometry or proxy_key != getattr(self, '_bounds_proxy_key', None)
        _sync_bounds_proxy(stage, session, frame, bounds_mode, refresh=refresh_proxy)
        self._bounds_proxy_key = proxy_key
        params = UsdImagingGL.RenderParams()
        params.frame = Usd.TimeCode(frame + getattr(self, '_pose_time_bump', 0.0))
        params.clearColor = Gf.Vec4f(0.0, 0.0, 0.0, 1.0) if wireframe_overlay else Gf.Vec4f(0.055, 0.08, 0.09, 1)
        params.enableLighting = draw_mode in ('shaded', 'solid')
        params.enableSceneLights = (draw_mode == 'shaded') and scene_materials
        params.enableSceneMaterials = scene_materials and (draw_mode == 'shaded')
        params.showRender = purpose in ('render', 'both')
        params.showProxy = purpose in ('proxy', 'both')
        params.showGuides = False
        params.complexity = 1.0 if not scene_materials else complexity_map.get(complexity_name, 1.1)
        params.drawMode = draw_mode_map[draw_mode]
        if draw_mode == 'wireframe':
            params.cullStyle = UsdImagingGL.CullStyle.CULL_STYLE_BACK
        params.enableSampleAlphaToCoverage = (draw_mode == 'shaded') and scene_materials
        transform_edit = transform_edit_view(stage, graph, request.get('transformGizmoNodeId'),
                                             request.get('transformEdit'), frame, view_conversion, self.camera_anchor[0])
        selection,selection_info=self.selection_resolver.resolve(transform_edit['paths'] if transform_edit is not None else request.get('selection',[]))
        engine.SetSelected([Sdf.Path(p) for p in selection if stage.GetPrimAtPath(p)])
        engine.SetSelectionColor(Gf.Vec4f(1,.55,.05,1))
        params.highlight=bool(selection)
        params.colorCorrectionMode = 'sRGB'
        if stage_changed:
            renderer_name = next((p['name'] for p in self.plugins if p['id'] == renderer), renderer)
            report_status(f'Hydra {renderer_name}: Rendering scene...')
        render_root = stage.GetPrimAtPath('/Render/BoundsProxy') if draw_mode == 'bounds' else stage.GetPseudoRoot()
        if not render_root or not render_root.IsValid():
            render_root = stage.GetPseudoRoot()
        render_start = time.perf_counter()
        iterations = 0
        shader_mode = (materials, draw_mode)
        shader_paths = self.storm_shader_paths.get(shader_mode, set())
        if shader_paths and not storm_preview:
            self.fbo.release()
            raise ValueError('Storm could not compile shaders for this output. Try Solid materials or a different renderer.')
        z_surf = None
        dfbo = getattr(self, 'depth_fbo', None)
        if draw_mode == 'wireframe' and dfbo is not None and dfbo.isValid():
            try:
                import numpy as _np
                depth_params = UsdImagingGL.RenderParams()
                depth_params.frame = params.frame
                depth_params.clearColor = Gf.Vec4f(0.0, 0.0, 0.0, 1.0)
                depth_params.enableLighting = False
                depth_params.enableSceneLights = False
                depth_params.enableSceneMaterials = False
                depth_params.showRender = params.showRender
                depth_params.showProxy = params.showProxy
                depth_params.showGuides = False
                depth_params.complexity = 1.0
                depth_params.drawMode = UsdImagingGL.DrawMode.DRAW_SHADED_FLAT
                depth_params.highlight = False
                engine.Render(render_root, depth_params)
                GL.glFinish()
                self.QtOpenGL.QOpenGLFramebufferObject.blitFramebuffer(
                    dfbo, self.fbo, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST,
                )
                dfbo.bind()
                surf_buf = GL.glReadPixels(0, 0, width, height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
                dfbo.release()
                self.fbo.bind()
                z_surf = _np.frombuffer(surf_buf, dtype=_np.float32).reshape((height, width))[::-1].copy()
                if wireframe_overlay:
                    GL.glClearColor(0.0, 0.0, 0.0, 1.0)
                else:
                    GL.glClearColor(0.055, 0.08, 0.09, 1)
                GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            except Exception as _occ_exc:
                z_surf = None
                print(f'Wireframe depth pre-pass skipped: {_occ_exc}', file=sys.stderr)
        while True:
            try:
                engine.Render(render_root, params)
            except Tf.ErrorException as error:
                paths = _storm_shader_failure_paths(error, shader_paths) if storm_preview else None
                if paths is None:
                    self.fbo.release()
                    raise
                # Storm has already tried its fallback and discarded any invalid
                # draw batches. Keep the framebuffer it produced.
                shader_paths.update(paths)
                self.storm_shader_paths[shader_mode] = shader_paths
            iterations += 1
            converged = engine.IsConverged()
            if interactive or converged or iterations >= 128 or time.perf_counter() - render_start > 3:
                break
        GL.glFinish()
        render_ms = (time.perf_counter() - render_start) * 1000
        capture_start = time.perf_counter()
        image = self.fbo.toImage()
        if draw_mode == 'wireframe':
            try:
                import numpy as _np
                qimg = image.convertToFormat(self.QtGui.QImage.Format.Format_RGBA8888)
                ptr = qimg.constBits()
                arr = _np.frombuffer(ptr, dtype=_np.uint8, count=width * height * 4).reshape((height, width, 4)).copy()
                z_wire = None
                if dfbo is not None and dfbo.isValid():
                    self.QtOpenGL.QOpenGLFramebufferObject.blitFramebuffer(
                        dfbo, self.fbo, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST,
                    )
                    dfbo.bind()
                    wire_buf = GL.glReadPixels(0, 0, width, height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT)
                    dfbo.release()
                    self.fbo.bind()
                    z_wire = _np.frombuffer(wire_buf, dtype=_np.float32).reshape((height, width))[::-1].copy()

                def _linearize_z(z_arr):
                    if is_ortho:
                        return near_clip + z_arr * (far_clip - near_clip)
                    ndc = z_arr * 2.0 - 1.0
                    return (2.0 * near_clip * far_clip) / _np.maximum(1e-6, (far_clip + near_clip - ndc * (far_clip - near_clip)))

                vis_weight = None
                lin_wire = _linearize_z(z_wire) if z_wire is not None else None
                if z_surf is not None and lin_wire is not None:
                    lin_surf = _linearize_z(z_surf)
                    fg = _np.where(z_surf < 0.99999, lin_surf, 0.0)
                    pad = _np.pad(fg, 2, mode='edge')
                    lin_max = _np.maximum.reduce([
                        pad[dy:dy + height, dx:dx + width]
                        for dy in range(5)
                        for dx in range(5)
                    ])
                    bias = _np.maximum(1e-4 * eye_distance, lin_max * 0.003)
                    allow = _np.where(lin_max > 0.0, lin_max + bias, far_clip * 2.0)
                    vis_weight = _np.where(lin_wire <= allow, 1.0, 0.0).astype(_np.float32)

                if wireframe_overlay:
                    # Convert wireframe luminance into clean antialiased alpha on white lines
                    luma = arr[:, :, :3].max(axis=2).astype(_np.float32) / 255.0
                    alpha = _np.clip(luma * 1.35, 0.0, 1.0)
                    if vis_weight is not None:
                        alpha = alpha * vis_weight
                    if (lin_wire is not None and wf_fade_start is not None and wf_fade_end is not None
                            and float(wf_fade_end) > float(wf_fade_start) and float(wf_fade_end) > 0.0):
                        d0 = max(1e-4, float(wf_fade_start) * eye_distance)
                        d1 = max(d0 + 1e-4, float(wf_fade_end) * eye_distance)
                        t = _np.clip((lin_wire - d0) / (d1 - d0), 0.0, 1.0)
                        fade = 1.0 - (t * t * (3.0 - 2.0 * t))
                        alpha = alpha * fade
                    out = _np.zeros_like(arr)
                    out[:, :, 0] = 255
                    out[:, :, 1] = 255
                    out[:, :, 2] = 255
                    out[:, :, 3] = _np.clip(alpha * 255.0, 0, 255).astype(_np.uint8)
                    image = self.QtGui.QImage(out.data, width, height, width * 4, self.QtGui.QImage.Format.Format_RGBA8888).copy()
                elif vis_weight is not None:
                    bg = _np.array([14.0, 20.0, 23.0], dtype=_np.float32)
                    rgb = arr[:, :, :3].astype(_np.float32)
                    vw = vis_weight[:, :, None]
                    arr[:, :, :3] = _np.clip(rgb * vw + bg * (1.0 - vw), 0.0, 255.0).astype(_np.uint8)
                    image = self.QtGui.QImage(arr.data, width, height, width * 4, self.QtGui.QImage.Format.Format_RGBA8888).copy()
            except Exception as _wf_exc:
                print(f'Wireframe occlusion/overlay post-process skipped: {_wf_exc}', file=sys.stderr)
        data = self.QtCore.QByteArray()
        buffer = self.QtCore.QBuffer(data)
        buffer.open(self.QtCore.QIODevice.OpenModeFlag.WriteOnly)
        # JPEG avoids PNG compression cost during motion; idle frames and wireframe overlays stay lossless PNG.
        use_jpeg = interactive and not wireframe_overlay
        encoding = 'jpeg' if use_jpeg else 'png'
        if not image.save(buffer, 'JPG' if use_jpeg else 'PNG', 85 if use_jpeg else -1):
            raise RuntimeError('Failed to encode viewport frame')
        buffer.close()
        encoded = bytes(data)
        picked_prim = None
        picked_material = None
        gizmo_stroke_result = None
        gizmo_stroke = request.get('gizmoStroke')
        if isinstance(gizmo_stroke, (list, tuple)) and len(gizmo_stroke) == 4:
            try:
                u0, v0, u1, v1 = [float(x) for x in gizmo_stroke]
                vc_inv = view_conversion.GetInverse()
                n_samples = 17
                ray_origins = []
                ray_dirs = []
                tan_half = math.tan(math.radians(fov * 0.5))
                for k in range(n_samples):
                    t_s = k / max(1, n_samples - 1)
                    u_p = u0 + (u1 - u0) * t_s
                    v_p = v0 + (v1 - v0) * t_s
                    if is_ortho:
                        ox = (u_p * 2.0 - 1.0) * ortho_half_width
                        oy = (1.0 - v_p * 2.0) * ortho_half_height
                        ro_v = eye + right * ox + camera_up * oy
                        rdir_v = (-forward).GetNormalized()
                        ro_s = vc_inv.Transform(ro_v)
                    else:
                        sx = (u_p * 2.0 - 1.0) * tan_half * aspect
                        sy = (1.0 - v_p * 2.0) * tan_half
                        rdir_v = (-forward + right * sx + camera_up * sy).GetNormalized()
                        ro_s = vc_inv.Transform(eye)
                    rd_s = vc_inv.TransformDir(rdir_v)
                    ray_origins.append((ro_s[0], ro_s[1], ro_s[2]))
                    ray_dirs.append((rd_s[0], rd_s[1], rd_s[2]))
                sd_v = right * ((u1 - u0) * aspect) + camera_up * (-(v1 - v0))
                sd_s = vc_inv.TransformDir(sd_v)
                cf_s = vc_inv.TransformDir(-forward)
                from viewport_bounds import raycast_stroke_polygons
                gizmo_stroke_result = raycast_stroke_polygons(
                    stage,
                    ray_origins,
                    ray_dirs,
                    Usd.TimeCode(frame),
                    screen_dir_world=(sd_s[0], sd_s[1], sd_s[2]),
                    camera_forward=(cf_s[0], cf_s[1], cf_s[2]),
                    view_conversion=view_conversion,
                )
            except Exception:
                gizmo_stroke_result = None
        picked_point = None
        picked_mirror_frame = None
        picked_distance = None
        picked_orbit = None
        pick = request.get('pick')
        pick_surface = bool(request.get('pickSurface'))
        pick_mesh_only = bool(request.get('pickMeshOnly'))
        pick_target_prim = str(request.get('pickTargetPrim') or '').strip() or None
        if isinstance(pick, (list, tuple)) and len(pick) == 2:
            picked_prim, surface_point = self._pick(engine, stage, view, frustum, params, pick, width, height)
            skip_volume = bool(request.get('pickSkipVolumes')) and is_volume_pick(stage, picked_prim)
            if pick_surface and not skip_volume:
                if surface_point is not None and all(math.isfinite(v) for v in surface_point):
                    picked_point = list(view_conversion.Transform(Gf.Vec3d(*surface_point)))
            elif picked_prim or pick_mesh_only:
                u_p = float(pick[0])
                v_p = float(pick[1])
                vc_inv = view_conversion.GetInverse()
                if is_ortho:
                    ox = (u_p * 2.0 - 1.0) * ortho_half_width
                    oy = (1.0 - v_p * 2.0) * ortho_half_height
                    ro_v = eye + right * ox + camera_up * oy
                    rdir_v = (-forward).GetNormalized()
                    ro_s = vc_inv.Transform(ro_v)
                else:
                    tan_half = math.tan(math.radians(fov * 0.5))
                    sx = (u_p * 2.0 - 1.0) * tan_half * aspect
                    sy = (1.0 - v_p * 2.0) * tan_half
                    rdir_v = (-forward + right * sx + camera_up * sy).GetNormalized()
                    ro_s = vc_inv.Transform(eye)
                rd_s = vc_inv.TransformDir(rdir_v)
                hit = None
                if skip_volume:
                    hit = raycast_through_volume(stage, ro_s, rd_s, Usd.TimeCode(frame))
                    picked_prim = hit['prim'] if hit else None
                elif picked_prim and (not pick_mesh_only or not is_excluded_mesh_pick(stage, picked_prim)):
                    hit = raycast_prim_hit(
                        stage,
                        picked_prim,
                        (ro_s[0], ro_s[1], ro_s[2]),
                        (rd_s[0], rd_s[1], rd_s[2]),
                        Usd.TimeCode(frame),
                    )
                if hit is None and pick_mesh_only:
                    hit = raycast_stage_mesh_hit(
                        stage,
                        (ro_s[0], ro_s[1], ro_s[2]),
                        (rd_s[0], rd_s[1], rd_s[2]),
                        Usd.TimeCode(frame),
                        preferred_prim=pick_target_prim,
                    )
                    picked_prim = hit["meshPath"] if hit is not None else None
                hit_mesh_path = None
                hit_face_index = None
                if hit is not None:
                    hit_s = hit["point"]
                    hit_v = view_conversion.Transform(Gf.Vec3d(*hit_s))
                    picked_point = [float(hit_v[0]), float(hit_v[1]), float(hit_v[2])]
                    mirror_frame = hit.get("mirrorFrame")
                    if mirror_frame:
                        picked_mirror_frame = {
                            "origin": list(view_conversion.Transform(Gf.Vec3d(*mirror_frame["origin"]))),
                            "axes": [list(view_conversion.TransformDir(Gf.Vec3d(*axis)).GetNormalized()) for axis in mirror_frame["axes"]],
                        }
                    hit_mesh_path = hit.get("meshPath")
                    hit_face_index = hit.get("faceIndex")
                    delta_v = hit_v - eye
                    fwd_v = (-forward).GetNormalized()
                    plane_dist = float(Gf.Dot(delta_v, fwd_v))
                    euclid_dist = float(delta_v.GetLength())
                    picked_distance = float(plane_dist if plane_dist > 1e-4 else euclid_dist)
                elif picked_prim:
                    prim_obj = stage.GetPrimAtPath(picked_prim)
                    if prim_obj and prim_obj.IsValid():
                        bbox = UsdGeom.BBoxCache(Usd.TimeCode(frame), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(prim_obj).ComputeAlignedBox()
                        if not bbox.IsEmpty():
                            mid_v = view_conversion.Transform(bbox.GetMidpoint())
                            delta_v = mid_v - eye
                            fwd_v = (-forward).GetNormalized()
                            plane_dist = float(Gf.Dot(delta_v, fwd_v))
                            euclid_dist = float(delta_v.GetLength())
                            picked_distance = float(plane_dist if plane_dist > 1e-4 else euclid_dist)
                if picked_prim and not pick_surface:
                    picked_material = resolve_prim_material(
                        stage,
                        picked_prim,
                        hit_mesh_path=hit_mesh_path,
                        face_index=hit_face_index,
                    )
                    if request.get('pickOrbit'):
                        if is_volume_pick(stage, picked_prim):
                            picked_orbit = raycast_through_volume(stage, ro_s, rd_s, Usd.TimeCode(frame))
                            if picked_orbit:
                                picked_orbit['point'] = list(view_conversion.Transform(Gf.Vec3d(*picked_orbit['point'])))
                        else:
                            picked_orbit = {'prim': picked_prim, 'point': picked_point}
        self.fbo.release()
        capture_ms = (time.perf_counter() - capture_start) * 1000
        binary_frame = bool(request.get('binaryFrame'))
        shader_warnings = []
        if shader_paths:
            paths = sorted(shader_paths)
            names = ', '.join(paths[:4]) + (f' and {len(paths) - 4} more' if len(paths) > 4 else '')
            shader_warnings.append(f'Storm could not compile shaders for {names}. It uses fallback shading where possible and skips batches it cannot draw.')
        response = {
                'width': width, 'height': height, 'renderer': renderer,
                'projection': projection,
                'viewProjection': [list(row) for row in view * frustum.ComputeProjectionMatrix()],
                'poseBones': live_pose_bones,
                'interactive': interactive, 'encoding': encoding, 'encodedBytes': len(encoded),
                'graphStats': self.graph_stats,
                'selectionInfo':selection_info,
                'transformEdit': transform_edit,
                'instancerHandles': usd_graph.instancer_handles(stage, frame) if graph and any(n.get('operation') == 'instancer' for n in graph.get('nodes', [])) else [],
                'pickedObject': usd_graph.instancer_pick_target(stage, picked_prim, frame) if picked_prim and graph and any(n.get('operation') == 'instancer' for n in graph.get('nodes', [])) else None,
                'pickedPrim': picked_prim,
                'pickedMaterial': picked_material,
                'pickedPoint': picked_point,
                'pickedMirrorFrame': picked_mirror_frame,
                'pickedOrbit': picked_orbit,
                'pickedDistance': picked_distance,
                'cameraSync': camera_sync,
                'cameraTransform': camera_transform,
                'materialMode': material_mode,
                'fallbackMaterials':fallback_materials,
                'hairGroomDeltas': committed_groom_deltas,
                'hairGroomNodeId': committed_groom_node_id,
                'hairSolveStats': hair_stats,
                'hairSimMs': hair_sim_ms,
                'groomEncodeMs': groom_encode_ms,
                'cacheEditNodeId': committed_cache_node_id,
                'cacheEditLayerId': committed_cache_layer_id,
                'cacheEditDeltas': committed_cache_deltas,
                'cacheEditMasks': committed_cache_masks,
                'cacheSimMs': cache_sim_ms,
                'surfaceDots': (
                    __import__('cache_edit').project_session_dots(stage, storm_cam_basis, frame=frame)
                    if 'cache_edit' in sys.modules else []
                ),
                'updateKind': 'groom-commit' if groom_committed else None,
                'invalidShaderInputs':shader_issues,
                'missingAssets': missing_assets,
                'warnings': (['Storm skipped OpenVDB volumes because its VDB plugin is unavailable. Connect the VDB Source to Fog and use RTX Path Tracing.']
                             if self.excluded_vdb_volumes and draw_mode != 'bounds' and preview else []) + ([f'{len(missing_assets)} shader asset(s) could not be resolved. '
                              + ((f'Solid fallback applied to {len(fallback_materials)} material(s); other materials remain enabled and source USD is unchanged.' if fallback_materials else 'No connected materials affected; scene shading is retained and source USD is unchanged.') if materials == 'auto' else
                                 'Scene materials may render incorrectly or transparently.' if scene_materials else
                                 'Solid preview does not use scene materials.')]
                             if missing_assets else []) + ([f'{len(shader_issues)} invalid shader primvar input(s). '+ ('Affected materials use solid fallback; no UV set was guessed or source USD changed.' if fallback_materials else 'Solid preview ignores these materials.')] if shader_issues else []) + shader_warnings + fog.warnings(graph, renderer),
                'rendererCapabilities': self.renderer_capabilities or {
                    'aovs': [str(aov) for aov in engine.GetRendererAovs()],
                    'pause': engine.IsPauseRendererSupported(),
                    'stop': engine.IsStopRendererSupported(),
                    'featureParity': 'not inferred; renderer-specific schema/material support requires verification'},
                'gpu': self.gpu, 'converged': converged, 'frame': frame,
                'cameraAnchor': (lambda _active_gizmo: {
                    'session': str(request.get('cameraSession') or ''),
                    'fit': int(request.get('frameFit', 0)),
                    'center': [float(self.camera_anchor[0][0]), float(self.camera_anchor[0][1]), float(self.camera_anchor[0][2])],
                    'radius': float(self.camera_anchor[1]),
                    'translation': list(self.camera_anchor_translation or [0.0, 0.0, 0.0]),
                    'transformTarget': _active_gizmo,
                    'gizmoOffset': __import__('viewport_bounds').transform_gizmo_offset(
                        stage,
                        graph,
                        _active_gizmo,
                        getattr(self, 'live_transforms', None),
                        getattr(self, 'live_grooms', None),
                        self.camera_anchor[0],
                        view_conversion=view_conversion,
                        frame=frame,
                    ),
                    'gizmoParentBasis': __import__('viewport_bounds').transform_gizmo_parent_basis(
                        _active_gizmo,
                        getattr(self, 'live_grooms', None),
                        view_conversion=view_conversion,
                        frame=frame,
                    ),
                })(__import__('viewport_bounds').transform_gizmo_translation(graph, request.get('transformGizmoNodeId'), request.get('transformEdit'))[0] or self.camera_anchor_target),
                'renderMs': round(render_ms, 2), 'captureMs': round(capture_ms, 2),
                'totalMs': round((time.perf_counter() - started) * 1000, 2),
                'pngBytes': len(encoded) if encoding == 'png' else 0,
                'gizmoStrokeResult': gizmo_stroke_result,
                'upAxis': req_up}
        if binary_frame:
            response['_binary_bytes'] = encoded
        else:
            response['image'] = f'data:image/{encoding};base64,' + base64.b64encode(encoded).decode('ascii')
        if (committed_groom_deltas is not None and self.pending_groom_graph is not None
                and not request.get('pick') and not camera_sync):
            self.pending_groom_frame = (
                groom_frame_view(request),
                {key: value for key, value in response.items() if key not in ('hairGroomDeltas', 'hairGroomNodeId')},
            )
        return response

    def _pick(self, engine, stage, view, frustum, params, pick, width, height):
        # Ctrl+click picking: narrow the render frustum to one pixel and use
        # Hydra's intersection test. Read-only; never edits the stage.
        from pxr import Gf, Sdf
        try:
            u = min(1.0, max(0.0, float(pick[0])))
            v = min(1.0, max(0.0, float(pick[1])))
            narrowed = frustum.ComputeNarrowedFrustum(
                Gf.Vec2d(2.0 * u - 1.0, 1.0 - 2.0 * v),
                Gf.Vec2d(1.0 / max(1, width), 1.0 / max(1, height)))
            result = engine.TestIntersection(view, narrowed.ComputeProjectionMatrix(),
                                             stage.GetPseudoRoot(), params)
        except Exception as e:
            sys.stderr.write(f'Hydra pick error: {e}\n')
            return None, None
        if not result:
            return None, None
        values = result if isinstance(result, (list, tuple)) else [result]
        hit = next((x for x in values if isinstance(x, Sdf.Path) and not x.isEmpty), None)
        if hit is None:
            return None, None
        prim = stage.GetPrimAtPath(hit)
        while not prim and hit != Sdf.Path.absoluteRootPath:
            hit = hit.GetParentPath()
            prim = stage.GetPrimAtPath(hit)
        point = next((x for x in values if isinstance(x, (Gf.Vec3d, Gf.Vec3f))), None)
        return (str(hit), point) if prim else (None, None)

    def close(self):
        # Destroy Hydra resources before Qt tears down their owning context.
        if self.selection_resolver is not None:self.selection_resolver.close()
        self.context.makeCurrent(self.surface)
        self.engine = None
        self.fbo = None
        self.stage = None
        self.graph_stages = []
        self.context.doneCurrent()


def viewport():
    global _viewport
    if _viewport is None:
        _viewport = Viewport()
        # Register after PySide imports so GPU cleanup precedes Qt's atexit hooks.
        atexit.register(close_viewport)
    return _viewport


def close_viewport():
    global _viewport
    if _viewport is not None:
        _viewport.close()
        _viewport = None


def dispatch(request):
    if not isinstance(request, dict):
        raise ValueError('Request must be an object')
    try:
        from pxr import Usd, UsdGeom
    except ImportError as exc:
        raise RuntimeError('OpenUSD unavailable. Configure ORCHFLOW_USD_ROOT and ORCHFLOW_PYTHON.') from exc
    operation = request.get('operation')
    if operation == 'clear_scene':
        clear_graph_caches()
        try:
            _here = globals().get('__file__')
            for _cand in (
                os.environ.get('ORCHFLOW_WORKER_DIR'),
                os.path.dirname(os.path.abspath(_here)) if _here else None,
                os.path.join(os.getcwd(), 'worker'),
                r'e:\CODINGPROJECTS\Rust\Sublayer\worker',
            ):
                if _cand and os.path.isdir(_cand) and _cand not in sys.path:
                    sys.path.insert(0, _cand)
                    break
            import hair_sim
            hair_sim.reset_hair_sessions()
            import cache_edit as _ce
            _ce.reset_cache_sessions()
            import fur_node as _fn
            _fn.reset_fur_mask_cache()
        except Exception:
            pass
        return {'cleared': True, 'cachedScenes': 0}
    if operation == 'cache_node_stage':
        import copy as _copy
        import re as _re
        import uuid as _uuid
        graph = request.get('graph')
        node_id = str(request.get('nodeId') or '').strip()
        project_path = str(request.get('projectPath') or '').strip()
        frame_val = float(request.get('frame') or 0.0)
        if not isinstance(graph, dict) or not node_id:
            raise ValueError('cache_node_stage requires graph and nodeId')
        if not project_path:
            raise ValueError('Save the project first so a project folder is set for caching')
        project_dir = os.path.dirname(os.path.abspath(project_path))
        if not os.path.isdir(project_dir):
            raise ValueError(f'Project folder does not exist: {project_dir}')
        cache_dir = os.path.join(project_dir, 'cache')
        os.makedirs(cache_dir, exist_ok=True)
        safe_id = _re.sub(r'[^A-Za-z0-9._-]+', '_', node_id).strip('._') or 'node'
        cache_path = os.path.join(cache_dir, f'{safe_id}.usdc')
        rel_cache_path = f'cache/{safe_id}.usdc'
        eval_graph = _copy.deepcopy(graph)
        eval_graph['targetNodeId'] = node_id
        eval_graph['projectDir'] = project_dir
        for n in eval_graph.get('nodes') or []:
            if n.get('id') == node_id:
                n.pop('diskCachePath', None)
        stage, keepalive, _stats = compile_graph(eval_graph, reload=False, frame=frame_val)
        flat_layer = stage.Flatten()
        tmp_path = os.path.join(cache_dir, f'.{safe_id}.{_uuid.uuid4().hex[:8]}.tmp.usdc')
        try:
            if not flat_layer.Export(tmp_path):
                raise RuntimeError(f'Failed to export node cache to {cache_path}')
            os.replace(tmp_path, cache_path)
        finally:
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        clear_graph_caches()
        del flat_layer, stage, keepalive
        return {
            'cachePath': rel_cache_path,
            'resolvedPath': cache_path,
            'nodeId': node_id,
            'bytes': os.path.getsize(cache_path),
        }
    if operation == 'release_node_cache':
        # Do not delete the .usdc file on disk so Undo can restore the cache link.
        clear_graph_caches()
        return {'released': True, 'removed': False}
    if operation == 'export_zbrush_goz':
        from usd_graph import export_zbrush_goz
        return export_zbrush_goz(request)
    if operation == 'fur_mask_save':
        import fur_node
        return fur_node.save_fur_mask_png(
            str(request.get('nodeId') or ''),
            str(request.get('assignmentId') or ''),
            str(request.get('destPath') or ''),
            int(request.get('resolution') or 1024),
        )
    if operation == 'fur_mask_action':
        import fur_node
        graph = (getattr(_viewport, 'current_graph', None) if _viewport is not None else None) or request.get('graph') or {}
        nid = str(request.get('nodeId') or '')
        fur_cfg = None
        for n in (graph.get('nodes') or []):
            if n.get('id') == nid and n.get('operation') == 'fur':
                fur_cfg = n.get('fur')
                break
        if fur_cfg is None:
            fur_cfg = request.get('fur') or {}
        dep_paths = {d['id']: d['path'] for d in (graph.get('dependencies') or []) if d.get('id') and d.get('path')}
        stage_cur = getattr(_viewport, 'stage', None) if _viewport is not None else None
        cam_cur = getattr(_viewport, 'last_camera_basis', None) if _viewport is not None else None
        raw_frame = request.get('frame')
        frame_val = float(raw_frame) if isinstance(raw_frame, (int, float, str)) else 0.0
        res = fur_node.step_fur_mask_brush(
            stage_cur,
            fur_cfg,
            dep_paths,
            nid,
            request,
            cam_cur or {'origin': (0, 0, 1), 'forward': (0, 0, -1), 'right': (1, 0, 0), 'up': (0, 1, 0)},
            frame=frame_val,
        )
        if res.get('changed') and _viewport is not None:
            _viewport.path = None
            usd_graph.clear_graph_caches()
        return res
    if operation == 'reset_hair':
        try:
            _here = globals().get('__file__')
            for _cand in (
                os.environ.get('ORCHFLOW_WORKER_DIR'),
                os.path.dirname(os.path.abspath(_here)) if _here else None,
                os.path.join(os.getcwd(), 'worker'),
                r'e:\CODINGPROJECTS\Rust\Sublayer\worker',
            ):
                if _cand and os.path.isdir(_cand) and _cand not in sys.path:
                    sys.path.insert(0, _cand)
                    break
            import hair_sim
            hair_sim.reset_hair_sessions()
            import cache_edit as _ce
            _ce.reset_cache_sessions()
        except Exception:
            pass
        if _viewport is not None:
            _viewport.pending_groom_graph = None
            _viewport.pending_groom_frame = None
            _viewport.path = None
        return {'reset': True}
    if operation == 'scene_children':
        return scene_children(request)
    if operation == 'globalskin_matches':
        from usd_graph import globalskin_matches
        return globalskin_matches(request)
    if operation == 'materialx_rule_matches':
        return materialx_rule_matches(request)
    if operation == 'asset_override_inputs':
        return asset_override_inputs(request)
    if operation == 'inspect_stage_materials':
        return inspect_stage_materials(request)
    if operation == 'inspect_stage_lights':
        return inspect_stage_lights(request)
    if operation == 'place_transform':
        return usd_graph.place_transform(request)
    if operation == 'inspect_stage_cameras':
        from scene_cameras import inspect_stage_cameras
        with usd_graph._skip_non_mesh_simulation(skip_hair=True):
            return inspect_stage_cameras(request)
    if operation == 'validate_md_garment_cache':
        graph = request['graph']
        with usd_graph._skip_non_mesh_simulation(skip_hair=True):
            compile_graph(graph, reload=bool(request.get('reload')))
        return {'valid': True}
    if operation == 'inspect_stage_curves':
        return inspect_stage_curves(request)
    if operation == 'inspect_animation':
        graph = request.get("graph")
        graph = json.loads(graph) if isinstance(graph, str) else graph
        stage, alive, _ = compile_graph(graph)
        value = stage.GetRootLayer().customLayerData.get("sublayerAnimationDiagnostics", {})
        return {"matches": value.get("matches", {}), "messages": list(value.get("messages", [])),
                "skippedCount": value.get("skippedCount", 0),
                "regions": {key: {field: list(vector) for field, vector in region.items()}
                            for key, region in value.get("regions", {}).items()}}
    if operation == 'resolve_head_uv':
        import numpy as np
        from pxr import Gf, UsdGeom
        graph = request.get('graph')
        graph = json.loads(graph) if isinstance(graph, str) else graph
        with usd_graph._skip_non_mesh_simulation(skip_hair=True):
            stage, alive, _ = compile_graph(graph)
        mesh_prim = None
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                pname = prim.GetName().lower()
                if 'head_lod0_mesh' in pname or (mesh_prim is None and 'head' in pname):
                    mesh_prim = prim
                    if 'head_lod0_mesh' in pname:
                        break
        if mesh_prim is None:
            return {'worldPoints': [], 'uvs': []}
        mesh = UsdGeom.Mesh(mesh_prim)
        pts_attr = mesh.GetPointsAttr().Get()
        if not pts_attr:
            return {'worldPoints': [], 'uvs': []}
        from pxr import Gf, UsdGeom, UsdSkel, Vt
        xform_cache = UsdGeom.XformCache()
        xf = xform_cache.GetLocalToWorldTransform(mesh_prim)
        skinned_pts = pts_attr
        try:
            skel_cache = UsdSkel.Cache()
            skel_root = UsdSkel.Root.Find(mesh_prim)
            if skel_root:
                skel_cache.Populate(skel_root, Usd.TraverseInstanceProxies())
                skin_query = skel_cache.GetSkinningQuery(mesh_prim)
                binding = UsdSkel.BindingAPI(mesh_prim)
                skel_prim = binding.GetInheritedSkeleton()
                if skin_query and skin_query.IsValid() and skel_prim:
                    skel_query = skel_cache.GetSkelQuery(skel_prim)
                    if skel_query and skel_query.IsValid():
                        xforms = skel_query.ComputeSkinningTransforms(Usd.TimeCode.Default())
                        if xforms:
                            pts_copy = Vt.Vec3fArray(pts_attr)
                            if skin_query.ComputeSkinnedPoints(xforms, pts_copy, Usd.TimeCode.Default()):
                                skinned_pts = pts_copy
                                # ComputeSkinnedPoints returns points in skeleton space, not mesh space!
                                xf = xform_cache.GetLocalToWorldTransform(skel_prim)
        except Exception:
            pass
        world_verts = np.array([tuple(xf.Transform(Gf.Vec3d(p))) for p in skinned_pts], dtype=np.float64)
        stage_up = str(UsdGeom.GetStageUpAxis(stage) or 'Y').upper()
        view_up = str(request.get('upAxis') or 'Y').upper()
        if stage_up == 'Z' and view_up == 'Y':
            # Rotate Z-up -> Y-up (-90 deg around X): (x, y, z) -> (x, z, -y)
            world_verts = np.stack([world_verts[:, 0], world_verts[:, 2], -world_verts[:, 1]], axis=1)
        elif stage_up == 'Y' and view_up == 'Z':
            # Rotate Y-up -> Z-up (+90 deg around X): (x, y, z) -> (x, -z, y)
            world_verts = np.stack([world_verts[:, 0], -world_verts[:, 2], world_verts[:, 1]], axis=1)
        st_pv = UsdGeom.PrimvarsAPI(mesh_prim).GetPrimvar('st')
        if not st_pv or not st_pv.HasValue():
            return {'worldPoints': [], 'uvs': []}
        st_vals = np.array(st_pv.Get(), dtype=np.float64)
        st_interp = st_pv.GetInterpolation()
        # Build per-corner (world_pos, uv) arrays for exact UV <-> 3D world lookup
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=np.int32)
        if st_interp == UsdGeom.Tokens.faceVarying:
            st_idx = st_pv.GetIndices()
            corner_uvs = st_vals[np.array(st_idx, dtype=np.int32)] if st_idx else st_vals[:len(fvi)]
            corner_pts = world_verts[fvi]
        else:
            corner_uvs = st_vals
            corner_pts = world_verts
        # Convert USD st (V=0 bottom) to image UV (V=0 top)
        img_uvs = np.stack([corner_uvs[:, 0], 1.0 - corner_uvs[:, 1]], axis=1)
        if request.get('returnMesh'):
            # Return a lightweight decimated skinned head mesh (pts + img_uvs) for 60fps client-side 3D marker dragging
            step = max(1, len(corner_pts) // 4500)
            pts_sub = corner_pts[::step]
            uvs_sub = img_uvs[::step]
            return {
                'meshPts': [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)] for p in pts_sub],
                'meshUvs': [[round(float(u[0]), 5), round(float(u[1]), 5)] for u in uvs_sub],
            }
        out_world = []
        for uv in (request.get('uvs') or []):
            q = np.array([float(uv[0]), float(uv[1])], dtype=np.float64)
            d2 = np.sum((img_uvs - q) ** 2, axis=1)
            idx = int(np.argmin(d2))
            p = corner_pts[idx]
            out_world.append([float(p[0]), float(p[1]), float(p[2])])
        out_uvs = []
        for wp in (request.get('worldPoints') or []):
            q = np.array([float(wp[0]), float(wp[1]), float(wp[2])], dtype=np.float64)
            d2 = np.sum((corner_pts - q) ** 2, axis=1)
            idx = int(np.argmin(d2))
            u, v = img_uvs[idx]
            out_uvs.append([float(u), float(v)])
        return {'worldPoints': out_world, 'uvs': out_uvs}
    if operation == 'inspect_stage_skeletons':
        return inspect_stage_skeletons(request)
    if operation == 'export_character_body':
        return export_character_body(request)
    if operation == 'export_md_bridge_handoff':
        return export_md_bridge_handoff(request)
    if operation == 'delete_source_conversion':
        from usd_graph import delete_source_conversion
        return delete_source_conversion(request)
    if operation == 'convert_source_to_usd':
        return convert_source_to_usd(request)
    if operation == 'materialx_document':
        return materialx_document(request)
    if operation == 'reconcile_upstream':
        return reconcile_upstream(request)
    if operation == 'apply_live_adjustment':
        return create_live_adjustment(request)
    if operation == 'export_live_output':
        stage,alive,stats=compile_graph(request['graph'],reload=True)
        return export_handoff(request,prepared=({},stage,alive),tag_identity=False)
    if operation == 'validate_manual_baseline':
        return validate_manual_baseline(request)
    if operation == 'review_publication':
        return review_publication(request)
    if operation == 'publish_reviewed':
        return publish_reviewed(request)
    if operation == 'reuse_handoff':
        return reuse_handoff(request)
    if operation == 'handoff_export':
        return export_handoff(request)
    if operation == 'coordinate_preflight':
        return coordinate_preflight(request)
    if operation == 'dependencies':
        from pxr import Sdf, UsdUtils
        import megascans
        path = request.get('path')
        if not isinstance(path, str) or not path.strip():
            raise ValueError('A USD root layer path is required')
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.json', '.fbx', '.gltf', '.glb', '.obj', '.goz'):
            stage = _open_source_stage(path)
            return {'files': megascans.collect_stage_external_files(stage, path), 'unresolved': []}
        root = Sdf.Layer.FindOrOpen(path)
        if root is None:
            raise ValueError('Unable to open USD root layer for dependency discovery')
        root.Reload()
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(path)
        files = {}
        for layer in layers:
            if layer.realPath:
                files[layer.realPath] = {'path': layer.realPath, 'kind': 'usd'}
        for asset in list(assets) + list(unresolved):
            # ComputeAllDependencies anchors unresolved assets against the layer
            # that authored them, including references in unselected variants.
            if asset:
                kind = 'usd' if os.path.splitext(asset)[1].lower() in ('.usd', '.usda', '.usdc', '.usdz') else 'asset'
                files.setdefault(asset, {'path': asset, 'kind': kind})
        root_key = os.path.normcase(os.path.realpath(path))
        return {'files': [entry for entry in files.values() if os.path.normcase(os.path.realpath(entry['path'])) != root_key],
                'unresolved': list(unresolved)}
    if operation == 'capabilities':
        result = {'version': '.'.join(map(str, Usd.GetVersion())), 'inspection': True,
                  'viewport': False, 'renderers': [], 'rendererDiscovery': 'unavailable'}
        try:
            v = viewport()
            result.update(viewport=True, renderers=v.plugins, gpu=v.gpu, glVersion=v.gl_version,
                          rendererDiscovery='installed delegates; compatibility checked on render')
        except Exception as exc:
            result['viewportError'] = str(exc)
        return result
    if operation == 'render':
        return viewport().render(request)
    if operation == 'render_output':
        return viewport().render_output(request)
    if operation == 'sp_build_materials':
        from sp_materials import build_sp_material_layer
        graph = request.get('graph')
        manifest = request.get('manifest')
        if not graph or not manifest:
            raise ValueError('sp_build_materials requires graph and manifest')
        with usd_graph._skip_non_mesh_simulation(skip_hair=True):
            stage, _keepalive, _ = compile_graph(json.loads(graph) if isinstance(graph, str) else graph)
        return build_sp_material_layer(
            stage, manifest, selection=request.get('selection'), node_id=request.get('nodeId'),
        )
    if operation == 'sp_extract_normal_maps':
        from sp_materials import extract_stage_normal_maps
        graph = request.get('graph')
        if not graph:
            raise ValueError('sp_extract_normal_maps requires graph')
        with usd_graph._skip_non_mesh_simulation(skip_hair=True):
            stage, _keepalive, _ = compile_graph(json.loads(graph) if isinstance(graph, str) else graph)
        return {'normalMaps': extract_stage_normal_maps(stage)}
    if operation == 'sp_extract_pbr_maps':
        from sp_materials import extract_stage_pbr_maps
        graph = request.get('graph')
        if not graph:
            raise ValueError('sp_extract_pbr_maps requires graph')
        selection = request.get('selection')
        with usd_graph._skip_non_mesh_simulation(skip_hair=True):
            stage, _keepalive, _ = compile_graph(json.loads(graph) if isinstance(graph, str) else graph)
        return {'pbrMaps': extract_stage_pbr_maps(stage, selection=usd_graph.resolve_handoff_selection(stage, selection))}
    if operation != 'inspect':
        raise ValueError('Unsupported USD worker operation')
    path = request.get('path')
    if not isinstance(path, str) or not path.strip():
        raise ValueError('A USD root layer path is required')
    keepalive=[]
    if request.get('graph'):
        graph=request['graph']
        stage,keepalive,_=compile_graph(json.loads(graph) if isinstance(graph,str) else graph)
    else:
        ext = os.path.splitext(path)[1].lower()
        if ext in ('.abc', '.obj', '.vdb', '.goz', '.fbx', '.gltf', '.glb', '.json', '.sublayer', '.orchflow'):
            stage = _open_source_stage(path)
        else:
            stage = Usd.Stage.Open(path, load=Usd.Stage.LoadNone)
    if stage is None:
        raise RuntimeError('Unable to open USD stage')
    roots = [{'path': str(p.GetPath()), 'type': p.GetTypeName()} for p in stage.GetPseudoRoot().GetChildren()]
    return {'rootLayer': stage.GetRootLayer().identifier,
            'upAxis': str(UsdGeom.GetStageUpAxis(stage)),
            'metersPerUnit': UsdGeom.GetStageMetersPerUnit(stage),
            'defaultPrim': str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
            'startTime': stage.GetStartTimeCode(), 'endTime': stage.GetEndTimeCode(),
            'rootPrims': roots, 'usedLayers': [l.identifier for l in stage.GetUsedLayers()],
            'payloadsLoaded': bool(request.get('graph')),
            'materialInspection':inspect_materials(stage),
            'note': 'Used layers are not an exhaustive asset dependency manifest.'}


def _log_worker_error(request, exc):
    try:
        import datetime, traceback
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        log_dir = os.path.join(base, 'Sublayer')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, 'worker-errors.log')
        if os.path.isfile(log_path) and os.path.getsize(log_path) > 2 * 1024 * 1024:
            backup = log_path + '.1'
            if os.path.isfile(backup):
                os.remove(backup)
            os.replace(log_path, backup)
        op = request.get('operation', 'render') if isinstance(request, dict) else 'unknown'
        renderer = request.get('renderer', '') if isinstance(request, dict) else ''
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] usd_worker op={op} renderer={renderer}: {exc}\n")
            f.write(traceback.format_exc() + "\n")
    except Exception:
        pass


def respond(request):
    try:
        return dispatch(request)
    except Exception as exc:
        _log_worker_error(request, exc)
        return {'error': str(exc)}


if __name__ == '__main__':
    try:
        if '--serve' in sys.argv:
            for line in sys.stdin:
                try:
                    request = json.loads(line)
                    result = respond(request)
                except Exception as exc:
                    result = {'error': str(exc)}
                binary_bytes = result.pop('_binary_bytes', None) if isinstance(result, dict) else None
                if binary_bytes is not None:
                    result['binaryBytes'] = len(binary_bytes)
                    sys.stdout.flush()
                    sys.stdout.buffer.write((_PROTOCOL + json.dumps(result) + '\n').encode('utf-8'))
                    sys.stdout.buffer.write(binary_bytes)
                    sys.stdout.buffer.flush()
                else:
                    print(_PROTOCOL + json.dumps(result), flush=True)
        else:
            print(json.dumps(respond(json.load(sys.stdin))))
    finally:
        close_viewport()


