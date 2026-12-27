def graph_digest(graph):
    # Rust serializes integral f64 values as 0.0 while JavaScript uses 0.
    # Graph identity must depend on values rather than JSON number spelling.
    import hashlib,json
    def canonical(value):
        if isinstance(value,float) and value.is_integer():return int(value)
        if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
        if isinstance(value,list):return [canonical(v) for v in value]
        return value
    return hashlib.sha256(json.dumps(canonical(graph),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def animation_environment_revision(graph):
    if (graph and any(node.get("operation") == "animation" for node in graph.get("nodes", []))):
        from animation_node import plugin_revision
        return plugin_revision(graph)
    return ""


"""Read-only USD graph evaluation. All generated layers are anonymous/in memory."""
import hashlib
import json
from contextlib import contextmanager
from functools import lru_cache
import os
import sys


def preview_dependency_revisions(graph=None, stage=None, extra_paths=()):
    """File revisions for prepared previews, independent of renderer objects."""
    paths = set(extra_paths)
    if graph:
        paths.update(dep["path"] for dep in graph.get("dependencies", []) if dep.get("path"))
    if stage is not None:
        paths.update(layer.realPath for layer in stage.GetUsedLayers() if layer.realPath and not layer.anonymous)
    revisions = []
    for path in sorted(paths):
        try:
            stamp = os.stat(path)
            revisions.append((path, stamp.st_mtime_ns, stamp.st_size))
        except OSError:
            revisions.append((path, None, None))
    return tuple(revisions)


def reload_changed_preview_layers(previous, current):
    """Refresh registered USD layers when file revisions have changed."""
    from pxr import Sdf

    for path, mtime, _ in set(current).difference(previous):
        if mtime is not None:
            layer = Sdf.Layer.Find(path)
            if layer:
                layer.Reload(True)


def report_status(phase, details=None):
    try:
        payload = {"phase": phase}
        if details:
            payload["details"] = details
        sys.stdout.write("ORCHFLOW_STATUS:" + json.dumps(payload) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


_SOURCE_STAGE_CACHE = {}
_MAX_SOURCE_STAGE_CACHE = 64
_MULTI_ROOT_CACHE = {}
_MAX_MULTI_ROOT_CACHE = 64
_NODE_RESULT_CACHE = {}
_NODE_MX_SELECTIONS_CACHE = {}
_GOZ_PARSE_CACHE = {}
_MAX_NODE_RESULT_CACHE = 128
_MATERIAL_SHADER_CACHE = {}
_MAX_MATERIAL_SHADER_CACHE = 128
_MATERIAL_SELECTION_CACHE = {}
_MAX_MATERIAL_SELECTION_CACHE = 32
_STAGE_TRAITS_CACHE = {}


def clear_graph_caches():
    _SOURCE_STAGE_CACHE.clear()
    _MULTI_ROOT_CACHE.clear()
    _NODE_RESULT_CACHE.clear()
    _NODE_MX_SELECTIONS_CACHE.clear()
    _GOZ_PARSE_CACHE.clear()
    _MATERIAL_SHADER_CACHE.clear()
    _MATERIAL_SELECTION_CACHE.clear()
    _STAGE_TRAITS_CACHE.clear()
    _BLENDER_FULL_LAYER_CACHE.clear()
    _BLENDER_STAGE_CACHE.clear()
    _BLENDER_GN_STAGE_CACHE.clear()
    try:
        import prim_item_cache as _pic
        _pic.clear_item_cache()
    except Exception:
        pass


def _shared_cache_root():
    override = (os.environ.get('ORCHFLOW_SHARED_CACHE_DIR') or '').strip()
    if override:
        return os.path.abspath(override)
    local_app_data = (os.environ.get('LOCALAPPDATA') or '').strip()
    if local_app_data:
        return os.path.join(local_app_data, 'Sublayer', 'cache')
    return os.path.join(os.path.expanduser('~'), '.cache', 'Sublayer')


def _shared_cache_dir(name):
    return os.path.join(_shared_cache_root(), name)


def _disk_cache_dirs():
    import tempfile

    tmp = tempfile.gettempdir()
    dirs = [
        _shared_cache_dir('materials'),
        _shared_cache_dir('blender'),
        _shared_cache_dir('projects'),
        _shared_cache_dir('obj'),
        _shared_cache_dir('alembic'),
        _shared_cache_dir('nodes'),
        os.path.join(tmp, 'sublayer_alembic_cache'),
        os.path.join(tmp, 'sublayer_blender_cache'),
        os.path.join(tmp, 'sublayer_project_cache'),
        os.path.join(tmp, 'sublayer_graph_cache'),
        os.path.join(tmp, 'sublayer_gltf_cache'),
        os.path.join(tmp, 'sublayer_metahuman_cache'),
        os.path.join(tmp, 'sublayer_hdri_blur_cache'),
        os.path.join(tmp, 'sublayer_sp_pbr'),
        os.path.join(tmp, 'sublayer_globalskin_cache'),
    ]
    seen = set()
    unique = []
    for d in dirs:
        norm = os.path.normcase(os.path.abspath(d))
        if norm not in seen:
            seen.add(norm)
            unique.append(d)
    return tuple(unique)


def _touch_cache_file(path):
    try:
        os.utime(path, None)
    except OSError:
        pass


def _cleanup_stale_source_cache(cache_dir, path_hash, keep_names):
    """Remove older cached versions of the same source file."""
    prefix = f'{path_hash}_'
    try:
        entries = os.listdir(cache_dir)
    except OSError:
        return
    for entry in entries:
        if (
            entry.startswith(prefix)
            and entry not in keep_names
            and '.tmp' not in entry
            and entry.endswith(('.usdc', '.json'))
        ):
            try:
                os.remove(os.path.join(cache_dir, entry))
            except OSError:
                pass


def _extracted_texture_cache_dirs():
    import tempfile

    tmp = tempfile.gettempdir()
    dirs = (
        os.path.join(tmp, 'sublayer_gltf_cache'),
        os.path.join(tmp, 'sublayer_sp_pbr'),
        os.path.join(tmp, 'sublayer_hdri_blur_cache'),
        os.path.join(tmp, 'sublayer_globalskin_cache'),
    )
    return tuple(os.path.normcase(os.path.abspath(d)) for d in dirs)


def _stage_cache_asset_deps(stage):
    """Return (existing_paths, missing_paths) for extracted-texture cache assets referenced by `stage` (including USD prototypes)."""
    from pxr import Sdf, Usd

    tex_roots = tuple(r.rstrip('\\/') + os.sep for r in _extracted_texture_cache_dirs())
    existing = set()
    missing = set()
    if stage is None:
        return existing, missing

    def _check_path(raw_path):
        if not raw_path or not isinstance(raw_path, str):
            return
        try:
            abs_p = os.path.abspath(raw_path)
            norm_p = os.path.normcase(abs_p)
        except Exception:
            return
        if not any(norm_p.startswith(root) for root in tex_roots):
            return
        if os.path.isfile(abs_p):
            existing.add(abs_p)
        else:
            missing.add(abs_p)

    def _scan_prim_range(prim_iter):
        for prim in prim_iter:
            for attr in prim.GetAuthoredAttributes():
                try:
                    tname = attr.GetTypeName()
                    if tname != Sdf.ValueTypeNames.Asset and tname != Sdf.ValueTypeNames.AssetArray:
                        continue
                    val = attr.Get()
                except Exception:
                    continue
                if isinstance(val, Sdf.AssetPath):
                    _check_path(val.resolvedPath or val.path)
                elif val is not None:
                    for item in val:
                        if isinstance(item, Sdf.AssetPath):
                            _check_path(item.resolvedPath or item.path)

    _scan_prim_range(stage.Traverse())
    for proto in stage.GetPrototypes():
        _scan_prim_range(Usd.PrimRange(proto))
    return existing, missing


def _prune_disk_caches(keep_paths=(), max_bytes=None, max_age_days=30):
    """Evict expired (>max_age_days) and oldest-used disk cache entries above max_bytes.

    Compiled stage caches (graph/node/project/etc.) are evicted before extracted
    texture caches (`sublayer_gltf_cache`, `sublayer_sp_pbr`, `sublayer_hdri_blur_cache`),
    and extracted texture asset folders are evicted atomically as whole units so a
    GLB/material cache never loses individual `img_*.png` textures while remaining alive.
    """
    import shutil
    import time

    if max_bytes is None:
        try:
            max_mb = float(os.environ.get('ORCHFLOW_DISK_CACHE_MAX_MB', '4096'))
        except ValueError:
            max_mb = 4096.0
        max_bytes = max(0, int(max_mb * 1024 * 1024))

    keep = {os.path.normcase(os.path.abspath(p)) for p in keep_paths if p}
    tex_roots = set(_extracted_texture_cache_dirs())
    cutoff = time.time() - (max_age_days * 86400) if max_age_days and max_age_days > 0 else None
    stage_entries = []
    # Group extracted texture caches by their immediate asset folder (or file if directly under root)
    tex_units = {}  # unit_key -> [max_mtime, total_unit_size, is_dir, unit_path, protected]
    total_size = 0

    for d in _disk_cache_dirs():
        if not os.path.isdir(d):
            continue
        d_norm = os.path.normcase(os.path.abspath(d))
        is_tex_cache = d_norm in tex_roots
        for root_dir, _dirs, files in os.walk(d):
            for name in files:
                if '.tmp' in name or name.endswith('.lock'):
                    continue
                full = os.path.join(root_dir, name)
                norm = os.path.normcase(os.path.abspath(full))
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                if is_tex_cache:
                    rel = os.path.relpath(full, d)
                    parts = rel.split(os.sep)
                    if len(parts) > 1:
                        unit_path = os.path.join(d, parts[0])
                        unit_is_dir = True
                    else:
                        unit_path = full
                        unit_is_dir = False
                    unit_key = os.path.normcase(os.path.abspath(unit_path))
                    is_protected = (norm in keep) or (unit_key in keep)
                    rec = tex_units.get(unit_key)
                    if rec is None:
                        tex_units[unit_key] = [st.st_mtime, st.st_size, unit_is_dir, unit_path, is_protected]
                    else:
                        if st.st_mtime > rec[0]:
                            rec[0] = st.st_mtime
                        rec[1] += st.st_size
                        if is_protected:
                            rec[4] = True
                    total_size += st.st_size
                else:
                    if cutoff is not None and st.st_mtime < cutoff and norm not in keep:
                        try:
                            os.remove(full)
                        except OSError:
                            pass
                        continue
                    total_size += st.st_size
                    stage_entries.append((st.st_mtime, st.st_size, full, norm))

    # Expire whole extracted texture units older than cutoff
    if cutoff is not None:
        for unit_key in list(tex_units.keys()):
            max_mtime, u_size, u_is_dir, u_path, u_protected = tex_units[unit_key]
            if max_mtime < cutoff and not u_protected:
                try:
                    if u_is_dir:
                        shutil.rmtree(u_path, ignore_errors=True)
                    else:
                        os.remove(u_path)
                    total_size -= u_size
                except OSError:
                    pass
                del tex_units[unit_key]

    if total_size <= max_bytes:
        return

    # 1. Evict compiled stage caches first (oldest mtime first)
    stage_entries.sort(key=lambda item: item[0])
    for _mtime, size, full, norm in stage_entries:
        if total_size <= max_bytes:
            break
        if norm in keep:
            continue
        try:
            os.remove(full)
            total_size -= size
        except OSError:
            pass
        if full.endswith('.usdc'):
            paired_json = full[:-5] + '.json'
            if os.path.normcase(os.path.abspath(paired_json)) not in keep and os.path.isfile(paired_json):
                try:
                    j_size = os.path.getsize(paired_json)
                    os.remove(paired_json)
                    total_size -= j_size
                except OSError:
                    pass

    if total_size <= max_bytes:
        return

    # 2. Only if still over budget, evict whole extracted texture units (oldest first)
    ordered_tex = sorted(tex_units.values(), key=lambda item: item[0])
    for _mtime, u_size, u_is_dir, u_path, u_protected in ordered_tex:
        if total_size <= max_bytes:
            break
        if u_protected:
            continue
        try:
            if u_is_dir:
                shutil.rmtree(u_path, ignore_errors=True)
            else:
                os.remove(u_path)
            total_size -= u_size
        except OSError:
            pass


def resolve_prim_material(stage, prim_path, hit_mesh_path=None, face_index=None):
    """Return the USD path of the material bound to ``prim_path`` (or hit face subset), or None."""
    if not stage or not prim_path:
        return None
    from pxr import Sdf, UsdGeom, UsdShade
    target_path = hit_mesh_path or prim_path
    prim = stage.GetPrimAtPath(Sdf.Path(target_path))
    if not prim or not prim.IsValid():
        prim = stage.GetPrimAtPath(Sdf.Path(prim_path))
    if not prim or not prim.IsValid():
        return None
    purposes = (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full)
    if face_index is not None and prim.IsA(UsdGeom.Imageable):
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
            elem_type = subset.GetElementTypeAttr().Get()
            if elem_type and elem_type != UsdGeom.Tokens.face:
                continue
            indices_vt = subset.GetIndicesAttr().Get()
            if indices_vt and int(face_index) in indices_vt:
                for purpose in purposes:
                    mat, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial(purpose)
                    if mat and mat.GetPrim().IsValid():
                        return str(mat.GetPath())
    for purpose in purposes:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)
        if mat and mat.GetPrim().IsValid():
            return str(mat.GetPath())
    if prim.IsA(UsdGeom.Imageable):
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
            for purpose in purposes:
                mat, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial(purpose)
                if mat and mat.GetPrim().IsValid():
                    return str(mat.GetPath())
    return None


def compute_material_users(stage):
    from pxr import Usd, UsdGeom, UsdShade
    prims = []
    for count, prim in enumerate(stage.Traverse(Usd.TraverseInstanceProxies())):
        if count >= 100000:
            raise ValueError('Material selection exceeds the 100,000-prim limit; narrow the preview scene')
        if prim.IsA(UsdGeom.Mesh) or (prim.IsA(UsdGeom.Subset) and prim.GetParent().IsA(UsdGeom.Mesh)):
            prims.append(prim)
    users = {}
    for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full):
        materials, _ = UsdShade.MaterialBindingAPI.ComputeBoundMaterials(prims, purpose)
        for prim, material in zip(prims, materials):
            if not material:
                continue
            mesh = prim.GetParent() if prim.IsA(UsdGeom.Subset) else prim
            users.setdefault(str(material.GetPath()), set()).add(str(mesh.GetPath()))
    return users


def query_scene_children(stage, request):
    import fnmatch
    import re
    from pxr import Sdf, Usd
    path = Sdf.Path(request.get('parent', '/'))
    if not path.IsAbsolutePath() or not path.IsPrimPath() and path != Sdf.Path.absoluteRootPath:
        raise ValueError('Hierarchy parent must be an absolute prim path')
    parent = stage.GetPseudoRoot() if path == Sdf.Path.absoluteRootPath else stage.GetPrimAtPath(path)
    if not parent:
        raise ValueError('Scene element no longer exists')
    offset = int(request.get('offset', 0))
    if offset < 0:
        raise ValueError('Invalid hierarchy offset')
    search = request.get('search', '')
    if not isinstance(search, str) or len(search) > 512:
        raise ValueError('Invalid object search')
    prim_type = request.get('primType', '')
    if not isinstance(prim_type, str) or len(prim_type) > 64:
        raise ValueError('Invalid prim type filter')
    prim_type = prim_type.strip()
    search_text = search.strip()
    replacement_choices = request.get('replacementChoices') is True
    replacement_picker = replacement_choices or request.get('replacementPicker') is True
    if replacement_picker:
        from source_replacements import selectable_prim
    if search_text or replacement_choices or prim_type:
        children = []
        needle = search_text.casefold()
        use_pattern = request.get('searchPattern') is True and bool(needle)
        single_pattern = None
        inc_patterns = []
        exc_patterns = []
        if use_pattern:
            if ',' in needle or needle.startswith('!'):
                for raw_term in needle.split(','):
                    term = raw_term.strip()
                    if not term:
                        continue
                    if term.startswith('!'):
                        exc = term[1:].strip()
                        if exc:
                            exc_patterns.append(re.compile(fnmatch.translate(exc)))
                    else:
                        inc_patterns.append(re.compile(fnmatch.translate(term)))
            else:
                single_pattern = re.compile(fnmatch.translate(needle))

        def _pattern_hits(compiled, p_path, p_name, p_label):
            return bool(
                compiled.fullmatch(p_path)
                or compiled.fullmatch(p_name)
                or (p_label and compiled.fullmatch(p_label))
            )

        for count, prim in enumerate(stage.Traverse(Usd.TraverseInstanceProxies())):
            if count >= 100000:
                raise ValueError('Object search exceeds the 100,000-prim budget; narrow the scene')
            if prim_type and (prim.GetTypeName() or 'Scope') != prim_type:
                continue
            prim_path = str(prim.GetPath()).casefold()
            prim_name = prim.GetName().casefold()
            label = str(prim.GetCustomDataByKey('sublayer:characterInputLabel') or '').casefold()
            if single_pattern is not None:
                if not _pattern_hits(single_pattern, prim_path, prim_name, label):
                    continue
            elif use_pattern:
                if exc_patterns and any(_pattern_hits(p, prim_path, prim_name, label) for p in exc_patterns):
                    continue
                if inc_patterns and not any(_pattern_hits(p, prim_path, prim_name, label) for p in inc_patterns):
                    continue
            elif needle and needle not in prim_path and needle not in label:
                continue
            if replacement_choices and (prim == stage.GetDefaultPrim() or not selectable_prim(prim)):
                continue
            children.append(prim)
            if len(children) > offset + 500:
                break
    else:
        children = parent.GetFilteredChildren(Usd.TraverseInstanceProxies())
    rows = []
    for prim in children[offset:offset + 500]:
        rows.append({
            'path': str(prim.GetPath()),
            'name': prim.GetCustomDataByKey('sublayer:characterInputLabel') or prim.GetName(),
            'type': prim.GetTypeName() or 'Scope',
            'instance': prim.IsInstance(),
            'instanceProxy': prim.IsInstanceProxy(),
            'hasChildren': bool(prim.GetFilteredChildren(Usd.TraverseInstanceProxies())),
            **({'replaceable': prim != stage.GetDefaultPrim() and selectable_prim(prim)} if replacement_picker else {}),
        })
    return {'children': rows, 'nextOffset': offset + 500 if offset + 500 < len(children) else None}


def inherit_stage_metrics(stage, upstream):
    """Layer-stack metadata is not inherited like prim opinions; author it on
    each private overlay root so graph outputs keep canonical axis/units/time."""
    from pxr import UsdGeom
    if not stage.GetRootLayer().anonymous:raise ValueError('Stage metrics may only be authored on private generated layers')
    UsdGeom.SetStageUpAxis(stage,UsdGeom.GetStageUpAxis(upstream))
    UsdGeom.SetStageMetersPerUnit(stage,UsdGeom.GetStageMetersPerUnit(upstream))
    for setter,getter in [('SetStartTimeCode','GetStartTimeCode'),('SetEndTimeCode','GetEndTimeCode'),('SetTimeCodesPerSecond','GetTimeCodesPerSecond'),('SetFramesPerSecond','GetFramesPerSecond')]:
        getattr(stage,setter)(getattr(upstream,getter)())


def editable_instance_path(stage, path):
    """Open only the containing instance chain in a private edit layer."""
    prim = stage.GetPrimAtPath(path)
    if prim.IsInstanceProxy():
        for prefix in path.GetPrefixes():
            ancestor = stage.GetPrimAtPath(prefix)
            if ancestor.IsInstance() and not ancestor.IsInstanceProxy():
                stage.OverridePrim(prefix).SetInstanceable(False)
        prim = stage.GetPrimAtPath(path)
    return prim


def _build_transform_matrix(transform):
    import math
    from pxr import Gf, Usd, UsdGeom
    transform = transform or {}
    values = {}
    for field, default in [('translation', [0, 0, 0]), ('rotation', [0, 0, 0]), ('scale', [1, 1, 1]), ('pivot', [0, 0, 0])]:
        value = transform.get(field, default)
        if not isinstance(value, list) or len(value) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
            raise ValueError('Invalid transform ' + field)
        values[field] = value
    temporary = Usd.Stage.CreateInMemory()
    form = UsdGeom.XformCommonAPI(UsdGeom.Xform.Define(temporary, '/Transform'))
    form.SetTranslate(Gf.Vec3d(*values['translation']))
    form.SetRotate(Gf.Vec3f(*values['rotation']), UsdGeom.XformCommonAPI.RotationOrderXYZ)
    form.SetScale(Gf.Vec3f(*values['scale']))
    prim = temporary.GetDefaultPrim() if temporary.GetDefaultPrim() else temporary.GetPrimAtPath('/Transform')
    matrix = UsdGeom.Xformable(prim).GetLocalTransformation()
    if 'pivot' in transform:
        pivot = Gf.Vec3d(*values['pivot'])
        matrix.SetTranslateOnly(matrix.ExtractTranslation() + pivot - matrix.TransformDir(pivot))
    return matrix


LIVE_TRANSFORM_PASSTHROUGH_OPS = frozenset({
    'transform',
    'output',
    'camera',
    'hdri',
    'light',
    'postfx',
    'materialx',
    'material_bind',
    'delete',
    'group',
    'fog',
    'source',
    'blender',
    'metahuman',
})


def _node_has_own_source_input(node):
    op = node.get('operation')
    if op == 'source':
        return bool(node.get('inputDependencyId'))
    if op == 'metahuman':
        return True
    if op == 'blender':
        if (node.get('blenderGeometryNodeObject') or '').strip():
            return False
        sel = node.get('blenderSelections')
        if isinstance(sel, list) and len(sel) == 0:
            return False
        return bool(
            node.get('nativeProjectDependencyId')
            or (node.get('nativePath') or '').strip()
            or node.get('publishedDependencyId')
            or node.get('inputDependencyId')
        )
    return False


def _sanitize_group_name(raw_name):
    import re
    cleaned = str(raw_name or '').strip()
    sanitized = re.sub(r'[^A-Za-z0-9_]', '_', cleaned) if cleaned else 'Group'
    if not sanitized or not (sanitized[0].isalpha() or sanitized[0] == '_'):
        sanitized = '_' + sanitized
    return sanitized


def _step_edge_prefixes(dst_node, edge_id, total_inputs):
    op = dst_node.get('operation')
    if op == 'group':
        group_mode = str(dst_node.get('groupMode') or 'reparent').strip().lower()
        base = '/Scene' if group_mode == 'merge' else f'/Scene/{_sanitize_group_name(dst_node.get("groupName"))}'
        if total_inputs <= 1:
            return [base]
        branch = 'Branch_' + hashlib.sha256(str(edge_id).encode()).hexdigest()[:16]
        return [base, f'{base}/{branch}']
    if total_inputs <= 1:
        return ['/Scene']
    return ['/Scene/Branch_' + hashlib.sha256(str(edge_id).encode()).hexdigest()[:16]]


def _step_edge_prefix(dst_node, edge_id, total_inputs):
    return _step_edge_prefixes(dst_node, edge_id, total_inputs)[0]


def composed_transform_prefixes(graph, node_id, target_id=None):
    """Return composed root path prefixes at `target_id` corresponding to `/Scene` on `node_id`."""
    if not isinstance(graph, dict):
        return ['/Scene']
    target = target_id if target_id is not None else graph.get('targetNodeId')
    if not target or target == node_id:
        return ['/Scene']
    lookup = {n['id']: n for n in (graph.get('nodes') or []) if isinstance(n, dict) and 'id' in n}
    if node_id not in lookup or target not in lookup:
        return ['/Scene']
    incoming = {nid: [] for nid in lookup}
    outgoing = {nid: [] for nid in lookup}
    for e in graph.get('edges') or []:
        if not isinstance(e, dict):
            continue
        s, t = e.get('source'), e.get('target')
        if s in lookup and t in lookup:
            incoming[t].append(e)
            outgoing[s].append(e)
    # Find nodes backwards-reachable from target so dead branches are ignored
    reachable_to_target = set()
    stack = [target]
    while stack:
        cur = stack.pop()
        if cur in reachable_to_target:
            continue
        reachable_to_target.add(cur)
        for e in incoming[cur]:
            stack.append(e['source'])
    if node_id not in reachable_to_target:
        return []
    prefixes = []
    seen_states = set()
    fwd_stack = [(node_id, '/Scene')]
    while fwd_stack:
        cur_id, cur_pfx = fwd_stack.pop()
        state = (cur_id, cur_pfx)
        if state in seen_states:
            continue
        seen_states.add(state)
        if cur_id == target:
            if cur_pfx not in prefixes:
                prefixes.append(cur_pfx)
            continue
        for e in outgoing[cur_id]:
            dst_id = e['target']
            if dst_id not in reachable_to_target:
                continue
            dst_node = lookup[dst_id]
            total_in = len(incoming[dst_id]) + (1 if _node_has_own_source_input(dst_node) else 0)
            suffix = cur_pfx[len('/Scene'):] if cur_pfx.startswith('/Scene') else ''
            for step_pfx in _step_edge_prefixes(dst_node, e.get('id', ''), total_in):
                fwd_stack.append((dst_id, step_pfx + suffix))
    return prefixes or ['/Scene']


def all_downstream_transform_prefixes(graph, node_id):
    """Return all downstream merge/group prefixes reachable forward from `node_id` anywhere in `graph`."""
    if not isinstance(graph, dict):
        return []
    lookup = {n['id']: n for n in (graph.get('nodes') or []) if isinstance(n, dict) and 'id' in n}
    if node_id not in lookup:
        return []
    incoming = {nid: [] for nid in lookup}
    outgoing = {nid: [] for nid in lookup}
    for e in graph.get('edges') or []:
        if not isinstance(e, dict):
            continue
        s, t = e.get('source'), e.get('target')
        if s in lookup and t in lookup:
            incoming[t].append(e)
            outgoing[s].append(e)
    prefixes = []
    seen = set()
    stack = [(node_id, '/Scene')]
    while stack:
        cur_id, cur_pfx = stack.pop()
        if (cur_id, cur_pfx) in seen:
            continue
        seen.add((cur_id, cur_pfx))
        if cur_pfx != '/Scene' and cur_pfx not in prefixes:
            prefixes.append(cur_pfx)
        for e in outgoing[cur_id]:
            dst_id = e['target']
            dst_node = lookup[dst_id]
            total_in = len(incoming[dst_id]) + (1 if _node_has_own_source_input(dst_node) else 0)
            suffix = cur_pfx[len('/Scene'):] if cur_pfx.startswith('/Scene') else ''
            for step_pfx in _step_edge_prefixes(dst_node, e.get('id', ''), total_in):
                stack.append((dst_id, step_pfx + suffix))
    return prefixes


def composed_transform_prim_paths(graph, node_id, local_prim_path, target_id=None):
    """Map a local prim path authored on `node_id`'s stage to its composed prim path(s) on `target_id`."""
    p = str(local_prim_path or '')
    prefixes = composed_transform_prefixes(graph, node_id, target_id=target_id)
    if p == '/Scene':
        return list(prefixes)
    if p.startswith('/Scene/'):
        suffix = p[len('/Scene'):]
        return [pfx + suffix for pfx in prefixes]
    return [p]


def compute_prim_transform_matrix(prim, world_delta_matrix):
    """Conjugate `world_delta_matrix` by `prim`'s parent-to-world transform so world-meter gizmo/inspector edits work under scaled/rotated parents."""
    from pxr import Gf, Sdf, UsdGeom
    if prim and prim.IsValid():
        parent = prim.GetParent()
        if parent and parent.IsValid() and parent.GetPath() != Sdf.Path.absoluteRootPath:
            pw = UsdGeom.XformCache().GetLocalToWorldTransform(parent)
            if pw != Gf.Matrix4d(1) and abs(pw.GetDeterminant()) > 1e-12:
                return pw * world_delta_matrix * pw.GetInverse()
    return world_delta_matrix


def apply_live_transform_node(node, attrs):
    """Update pre-recorded live transform attributes in place for `node`."""
    matrix = _build_transform_matrix(node.get('transform'))
    for attr in attrs or ():
        if not attr or not attr.IsValid():
            continue
        eff = compute_prim_transform_matrix(attr.GetPrim(), matrix)
        attr.Set(eff)


def transform_only_node(prev_graph, next_graph, live_transforms):
    if not isinstance(prev_graph, dict) or not isinstance(next_graph, dict):
        return None
    target_id = next_graph.get('targetNodeId')
    if not target_id or prev_graph.get('targetNodeId') != target_id:
        return None
    if any(
        prev_graph.get(k) != next_graph.get(k)
        for k in set(prev_graph.keys()) | set(next_graph.keys())
        if k != 'nodes'
    ):
        return None
    prev_nodes = prev_graph.get('nodes')
    next_nodes = next_graph.get('nodes')
    if not isinstance(prev_nodes, list) or not isinstance(next_nodes, list) or len(prev_nodes) != len(next_nodes):
        return None
    changed_node = None
    for pn, nn in zip(prev_nodes, next_nodes):
        if pn == nn:
            continue
        if (
            not isinstance(pn, dict)
            or not isinstance(nn, dict)
            or pn.get('id') != nn.get('id')
            or nn.get('id') not in live_transforms
            or nn.get('operation') != 'transform'
        ):
            return None
        if {k: v for k, v in pn.items() if k != 'transform'} != {k: v for k, v in nn.items() if k != 'transform'}:
            return None
        if nn.get('sceneTransform') or any(row.get('transform') for row in nn.get('transformTargets') or []):
            return None
        if changed_node is not None:
            return None
        changed_node = nn
    return changed_node



def _clear_curve_reset_xform_stack(prim, xform_cache=None):
    """Clear !resetXformStack! on `prim` while preserving its exact world transform and widths."""
    from pxr import Gf, Sdf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    if not xf.GetResetXformStack():
        return False
    cache = xform_cache if xform_cache is not None else UsdGeom.XformCache()
    parent = prim.GetParent()
    parent_world = (
        cache.GetLocalToWorldTransform(parent)
        if parent and parent.IsValid() and parent.GetPath() != Sdf.Path.absoluteRootPath
        else Gf.Matrix4d(1.0)
    )
    xf.SetResetXformStack(False)
    if parent_world != Gf.Matrix4d(1.0):
        prepend_root_transform(prim, parent_world.GetInverse(), 'unreset')
    if xform_cache is not None:
        xform_cache.Clear()
    return True


def _unreset_descendant_curves(target_prim):
    """Clear !resetXformStack! on descendant BasisCurves while preserving their current world pose.

    Generated hair/fur/eyebrow curves previously authored !resetXformStack! so world-space
    points would not double-transform, which caused downstream Transform/Group nodes to be
    ignored. Canceling the existing parent transform via an outer op before applying a new
    ancestor transform preserves points, widths, and extents while letting downstream
    Transform/Group nodes move the curves rigidly at zero runtime cost.
    """
    from pxr import Usd, UsdGeom

    if not target_prim or not target_prim.IsValid():
        return
    stage = target_prim.GetStage()
    reset_paths = []
    for p in Usd.PrimRange(target_prim, Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.BasisCurves) and UsdGeom.Xformable(p).GetResetXformStack():
            reset_paths.append(p.GetPath())
    if not reset_paths:
        return

    # De-instance only the specific ancestors needed to edit legacy !resetXformStack! curves.
    for path in reset_paths:
        p = stage.GetPrimAtPath(path)
        while p and p.IsValid() and p.IsInstanceProxy():
            anc = p.GetParent()
            while anc and anc.IsValid() and not anc.IsInstance():
                anc = anc.GetParent()
            if not anc or not anc.IsValid():
                break
            anc.SetInstanceable(False)
            p = stage.GetPrimAtPath(path)

    xform_cache = UsdGeom.XformCache()
    for path in reset_paths:
        p = stage.GetPrimAtPath(path)
        if not p or not p.IsValid() or p.IsInstanceProxy() or not p.IsA(UsdGeom.BasisCurves):
            continue
        _clear_curve_reset_xform_stack(p, xform_cache)


def resolve_transform_paths(stage, targets, downstream_prefixes=None):
    from pxr import Sdf, Usd, UsdGeom
    exact = {p for row in targets if row.get('enabled', True) for p in row.get('paths') or []}
    raw_patterns = [
        str(row.get('pattern') or '').strip()
        for row in targets
        if row.get('enabled', True) and row.get('paths') is None and str(row.get('pattern') or '').strip()
    ]
    if not (raw_patterns or exact):
        return []
    patterns = list(raw_patterns)
    for pat in raw_patterns:
        for pfx in (downstream_prefixes or ()):
            if pfx != '/Scene' and not stage.GetPrimAtPath(pfx):
                if pat.lower() == pfx.lower():
                    patterns.append('/Scene')
                elif pat.lower().startswith(pfx.lower() + '/'):
                    patterns.append('/Scene' + pat[len(pfx):])
    render_root = Sdf.Path('/Render')
    matched_paths = []
    candidates = stage.Traverse(Usd.TraverseInstanceProxies()) if patterns else (
        stage.GetPrimAtPath(path) for path in sorted(exact) if Sdf.Path.IsValidPathString(path)
    )
    for prim in candidates:
        if not prim:
            continue
        path = prim.GetPath()
        if path.HasPrefix(render_root) or not UsdGeom.Xformable(prim):
            continue
        path_str = str(path)
        if path_str in exact or any(_hair_query_matches(pattern, path_str) for pattern in patterns):
            matched_paths.append(path)
    matched_set = set(matched_paths)
    return [path for path in matched_paths if not any(parent in matched_set for parent in path.GetPrefixes()[:-1])]


def transform_paths_pivot(stage, paths, time_code):
    from pxr import Gf, UsdGeom

    cache = UsdGeom.XformCache(time_code)
    pivot = Gf.Vec3d(0)
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        form = UsdGeom.Xformable(prim)
        op = next((op for op in form.GetOrderedXformOps()
                   if not op.IsInverseOp() and op.GetOpName() in ('xformOp:translate:pivot', 'xformOp:translate:rotatePivot')), None)
        local = op.Get(time_code) if op else None
        pivot += cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(*local) if local is not None else Gf.Vec3d(0))
    return pivot / len(paths)


def transform_scene_value(node):
    # Old filter rows still share the original Transform value. A separate
    # root edit allows their projects to move the whole scene independently.
    if node.get('sceneTransform') is not None:
        return node['sceneTransform']
    if any(not row.get('independent') for row in node.get('transformTargets') or []):
        return {}
    return node.get('transform') or {}


def transform_selection_paths(stage, rows, edit):
    from pxr import Sdf, UsdGeom

    row_ids = edit.get('rowIds') or []
    if row_ids:
        return resolve_transform_paths(stage, [row for row in rows if row['id'] in row_ids])
    path = edit.get('prim')
    if isinstance(path, str) and Sdf.Path.IsValidPathString(path):
        path = Sdf.Path(path)
        prim = stage.GetPrimAtPath(path) if path.IsAbsolutePath() and path.IsPrimPath() else None
        if prim and UsdGeom.Xformable(prim):
            return [prim.GetPath()]
    return []


def apply_transform(stage, node, default_target=None, live_ops=None, downstream_prefixes=None, frame=0.0):
    from pxr import Usd

    label = 'node_' + hashlib.sha256(str(node.get('id', '')).encode()).hexdigest()[:16]
    targets = node.get('transformTargets') or []
    legacy = [row for row in targets if not row.get('independent')]
    def author(prim, matrix, suffix='', track=False):
        _unreset_descendant_curves(prim)
        attr = prepend_root_transform(prim, compute_prim_transform_matrix(prim, matrix), label + suffix,
                                      keep_identity=track and live_ops is not None)
        if track and live_ops is not None and attr is not None:
            live_ops.append(attr)

    if legacy:
        matrix = _build_transform_matrix(node.get('transform'))
        for path in resolve_transform_paths(stage, legacy, downstream_prefixes):
            prim = editable_instance_path(stage, path)
            if prim and not prim.IsInstanceProxy():
                author(prim, matrix, track=True)

    for index, row in enumerate(targets):
        transform = row.get('transform')
        if not transform or not row.get('enabled', True):
            continue
        paths = resolve_transform_paths(stage, [row], downstream_prefixes)
        if not paths:
            continue
        if 'pivot' not in transform:
            transform = {**transform, 'pivot': list(transform_paths_pivot(stage, paths, Usd.TimeCode(frame)))}
        matrix = _build_transform_matrix(transform)
        for path in paths:
            prim = editable_instance_path(stage, path)
            if prim and not prim.IsInstanceProxy():
                author(prim, matrix, f'_row_{index}')

    if default_target is not None and hasattr(default_target, 'GetPrim'):
        default_target = default_target.GetPrim()
    if default_target and default_target.IsValid() and (not legacy or node.get('sceneTransform') is not None):
        author(default_target, _build_transform_matrix(transform_scene_value(node)), '_scene' if legacy else '', track=not legacy)


def place_transform(request):
    """Compute a project edit using the same prim filter as Transform evaluation."""
    import math
    from pxr import Gf, Usd
    from viewport_bounds import compute_selection_bounds

    graph = request['graph']
    target = graph['targetNodeId']
    node = next((n for n in graph['nodes'] if n['id'] == target and n['operation'] == 'transform'), None)
    if node is None:
        raise ValueError('Select a Transform node')
    frame = float(request.get('frame', 0.0))
    if isinstance(request.get('edit'), dict):
        return place_transform_selection(graph, node, request['edit'], frame, request.get('point'))
    transform = node.get('transform') or {}
    matrix = _build_transform_matrix(transform)
    live = {}
    stage, _keepalive, _ = compile_graph(graph, frame=frame, live_transforms=live)
    attrs = live.get(target, [])
    if not attrs:
        raise ValueError('The Transform filter matches no geometry')

    destination = request.get('point')
    if destination is None or 'pivot' not in transform:
        # These ops belong to the selected node's anonymous edit layer. Make
        # only those ops identity to measure the input in the node's space.
        for attr in attrs:
            attr.Set(Gf.Matrix4d(1))
        bounds = compute_selection_bounds(stage, [attr.GetPrim().GetPath() for attr in attrs], Usd.TimeCode(frame))
        if bounds is None or bounds.IsEmpty():
            raise ValueError('The Transform filter matches no geometry with bounds')
        pivot = bounds.GetMidpoint()
    else:
        pivot = Gf.Vec3d(*transform['pivot'])

    if destination is None:
        translation = matrix.Transform(pivot) - pivot
    else:
        if len(destination) != 3 or not all(math.isfinite(value) for value in destination):
            raise ValueError('The surface hit must be a finite XYZ point')
        translation = Gf.Vec3d(*destination) - pivot
    return {'pivot': list(pivot), 'translation': list(translation)}


def place_transform_selection(graph, node, edit, frame, destination):
    """Measure the editable row before its own transform and the outer scene transform."""
    import math
    from pxr import Gf, Usd
    from viewport_bounds import compute_selection_bounds

    rows = node.get('transformTargets') or []
    scoped = bool(edit.get('rowIds') or edit.get('prim'))
    scene_transform = transform_scene_value(node)
    value = scene_transform
    snapshot_rows = rows
    if scoped:
        idx = next((i for i, row in enumerate(rows) if row['id'] == edit.get('editRowId')), len(rows))
        value = (rows[idx].get('transform') or {}) if idx < len(rows) and rows[idx].get('enabled', True) else {}
        snapshot_rows = [row if i < idx else {**row, 'transform': None} for i, row in enumerate(rows)]
    snapshot = {**node, 'sceneTransform': {}, 'transformTargets': snapshot_rows}
    snapshot_graph = {**graph, 'nodes': [snapshot if item is node else item for item in graph['nodes']]}
    stage, _keepalive, _ = compile_graph(snapshot_graph, frame=frame)
    paths = transform_selection_paths(stage, rows, edit) if scoped else [stage.GetDefaultPrim().GetPath()]
    time = Usd.TimeCode(frame)
    bounds = compute_selection_bounds(stage, paths, time)
    if bounds is None or bounds.IsEmpty():
        raise ValueError('The Transform selection matches no geometry with bounds')
    old_pivot = Gf.Vec3d(*value['pivot']) if 'pivot' in value else (
        transform_paths_pivot(stage, paths, time) if scoped else Gf.Vec3d(0)
    )
    if destination is None:
        pivot = bounds.GetMidpoint()
        matrix = _build_transform_matrix({**value, 'pivot': list(old_pivot)})
        translation = matrix.Transform(pivot) - pivot
    else:
        if len(destination) != 3 or not all(math.isfinite(component) for component in destination):
            raise ValueError('The surface hit must be a finite XYZ point')
        point = Gf.Vec3d(*destination)
        if scoped:
            scene_matrix = _build_transform_matrix(scene_transform)
            if abs(scene_matrix.GetDeterminant()) < 1e-12:
                raise ValueError('Surface placement requires nonzero scene scale')
            point = scene_matrix.GetInverse().Transform(point)
        pivot = old_pivot
        translation = point - pivot
    return {'pivot': list(pivot), 'translation': list(translation), 'paths': [str(path) for path in paths]}


def prepend_root_transform(prim,matrix,label,*,keep_identity=False):
    """Apply an outer transform on an existing scene root without a parent prim."""
    from pxr import UsdGeom,Sdf,Gf
    if not keep_identity and matrix==Gf.Matrix4d(1):return None
    form=UsdGeom.Xformable(prim)
    order=[str(value) for value in (form.GetXformOpOrderAttr().Get() or [])]
    name='xformOp:transform:'+label
    while prim.GetAttribute(name):name+='_' 
    attr=prim.CreateAttribute(name,Sdf.ValueTypeNames.Matrix4d,custom=False);attr.Set(matrix)
    reset=['!resetXformStack!'] if '!resetXformStack!' in order else []
    form.GetXformOpOrderAttr().Set(reset+[name]+[value for value in order if value!='!resetXformStack!'])
    return attr


def asset_key(path):
    return os.path.normcase(os.path.realpath(path)) if not path.startswith('anon:') else path


def asset_override_probe(layer):
    """Read asset/composition opinions without copying numeric geometry arrays.

    Sparse reference replacement is supported for file-backed layers without
    sublayers/variant contributions. Complex stacks retain the existing path.
    """
    from pxr import Sdf
    probe=Sdf.Layer.CreateAnonymous('asset-opinions.usda')
    if layer.anonymous or layer.subLayerPaths:
        probe.TransferContent(layer)
        return probe,False
    paths=[]
    layer.Traverse(Sdf.Path.absoluteRootPath,lambda path:paths.append(path))
    if any(path.ContainsPrimVariantSelection() for path in paths):
        probe.TransferContent(layer)
        return probe,False
    for key in layer.pseudoRoot.ListInfoKeys():
        if key not in ('subLayers','subLayerOffsets'):
            probe.pseudoRoot.SetInfo(key,layer.pseudoRoot.GetInfo(key))
    for path in paths:
        if path.IsPropertyPath():
            attr=layer.GetAttributeAtPath(path)
            if attr and attr.typeName in (Sdf.ValueTypeNames.Asset,Sdf.ValueTypeNames.AssetArray):
                Sdf.CreatePrimInLayer(probe,path.GetPrimPath())
                if not Sdf.CopySpec(layer,path,probe,path):raise ValueError('Unable to copy asset opinion')
        elif path.IsPrimPath():
            prim=layer.GetPrimAtPath(path)
            if not prim:continue
            for field in ('references','payload'):
                if prim.HasInfo(field):
                    target=Sdf.CreatePrimInLayer(probe,path)
                    items=prim.GetInfo(field).ApplyOperations([])
                    if field=='references':target.referenceList.explicitItems=items
                    else:target.payloadList.explicitItems=items
    return probe,True


def override_stage(upstream, rules, files, keepalive, cache):
    """Copy affected layer specs only; keep composition arcs and instanceability.

    Anonymous replacement layers are shared for identical input/rule signatures.
    No source layer is edited, saved, or flattened by this operation.
    """
    from pxr import Sdf, Usd, UsdUtils
    if not rules:
        return upstream
    signature = (upstream.GetRootLayer().identifier, json.dumps(rules, sort_keys=True))
    if signature in cache:
        return cache[signature]
    replacements = {}
    for rule in rules:
        target = files.get(rule.get('replacementDependencyId'))
        if not target:
            raise ValueError('Asset Override replacement file link is missing')
        replacements[asset_key(rule['originalPath'])] = os.path.abspath(target)
    root = upstream.GetRootLayer()
    layers = {layer.identifier: layer for layer in upstream.GetUsedLayers()}
    pending = list(layers.values())
    while pending:
        owner = pending.pop()
        for path in owner.GetCompositionAssetDependencies():
            if not path:
                continue
            child = Sdf.Layer.FindOrOpen(Sdf.ComputeAssetPathRelativeToLayer(owner, path))
            if child and child.identifier not in layers:
                layers[child.identifier] = child
                pending.append(child)
    changes, parents, probes, sparse_layers = {}, {}, {}, set()
    for identifier, layer in layers.items():
        origins = json.loads(layer.customLayerData.get('orchflowAssetOrigins', '{}'))
        edits = {}
        # ModifyAssetPaths also visits asset arrays, samples, references and payloads.
        probe,sparse=asset_override_probe(layer)
        probes[identifier]=probe
        if sparse:sparse_layers.add(identifier)
        def inspect(path):
            if not path:
                return path
            anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, path)
            original = origins.get(asset_key(anchored), anchored)
            if asset_key(original) in replacements:
                edits[path] = (replacements[asset_key(original)], original)
            return path
        UsdUtils.ModifyAssetPaths(probe, inspect)
        if edits:
            changes[identifier] = edits
        for path in layer.GetCompositionAssetDependencies():
            if not path:
                continue
            anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, path)
            child = Sdf.Layer.Find(anchored)
            if child:
                parents.setdefault(child.identifier, set()).add(identifier)
    affected = set(changes)
    queue = list(affected)
    while queue:
        for parent in parents.get(queue.pop(), []):
            if parent not in affected:
                affected.add(parent)
                queue.append(parent)
    if root.identifier not in affected:
        return upstream
    clones = {identifier: Sdf.Layer.CreateAnonymous('asset-override.usda') for identifier in affected}
    for identifier, clone in clones.items():
        layer = layers[identifier]
        clone.TransferContent(probes[identifier])
        origins = json.loads(layer.customLayerData.get('orchflowAssetOrigins', '{}'))
        def replace(path):
            if not path:
                return path
            anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, path)
            if path in changes.get(identifier, {}):
                target, original = changes[identifier][path]
                origins[asset_key(target)] = original
                return target
            child = Sdf.Layer.Find(anchored)
            if child and child.identifier in clones:
                return clones[child.identifier].identifier
            return anchored
        UsdUtils.ModifyAssetPaths(clone, replace)
        if identifier in sparse_layers:clone.subLayerPaths=[layer.identifier]
        metadata = dict(clone.customLayerData)
        metadata['orchflowAssetOrigins'] = json.dumps(origins)
        clone.customLayerData = metadata
    result = Usd.Stage.Open(clones[root.identifier])
    inherit_stage_metrics(result,upstream)
    keepalive.extend([*clones.values(), result])
    cache[signature] = result
    return result


def _stage_traits(stage):
    from pxr import Usd, UsdSkel
    key = stage.GetRootLayer().identifier
    cached = _STAGE_TRAITS_CACHE.get(key)
    if cached is not None:
        return cached
    skel = False
    inst = bool(stage.GetPrototypes())
    for p in stage.Traverse():
        if not inst and (p.IsInstanceable() or p.IsInstance()):
            inst = True
        if not skel and (p.IsA(UsdSkel.Root) or p.IsA(UsdSkel.Skeleton)):
            skel = True
        if inst and skel:
            break
    if not skel:
        for proto in stage.GetPrototypes():
            for p in Usd.PrimRange(proto):
                if p.IsA(UsdSkel.Root) or p.IsA(UsdSkel.Skeleton):
                    skel = True
                    break
            if skel:
                break
    if len(_STAGE_TRAITS_CACHE) >= 256:
        _STAGE_TRAITS_CACHE.clear()
    res = (skel, inst)
    _STAGE_TRAITS_CACHE[key] = res
    return res


def has_skeleton(stage):
    return _stage_traits(stage)[0]


def stage_has_instances(stage):
    return _stage_traits(stage)[1]


def mark_reference_instanceable(prim, upstream, enable=True):
    # USD 25.08's legacy skeleton adapter cannot populate a SkelRoot nested
    # inside native instance prototypes. Keep shared reference arcs/specs but
    # allow separate skeleton evaluation. Ordinary mesh assets stay instanced
    # unless instancing is explicitly disabled (e.g. for hero assets/component authoring).
    prim.SetInstanceable(bool(enable) and not has_skeleton(upstream))


def find_blender_executable():
    import os, shutil
    appdata = os.environ.get('APPDATA')
    if appdata:
        cfg = os.path.join(appdata, 'com.orchflow.desktop', 'applications.json')
        if os.path.isfile(cfg):
            try:
                import json
                with open(cfg, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for app in data.get('applications', []):
                    if app.get('id') == 'blender' and app.get('executable'):
                        exe = app['executable']
                        if os.path.isfile(exe):
                            return exe
            except Exception:
                pass
    candidates = [
        r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender\blender.exe",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    which = shutil.which("blender")
    if which:
        return which
    return None


_BLENDER_FULL_LAYER_CACHE = {}
_BLENDER_STAGE_CACHE = {}
_BLENDER_GN_STAGE_CACHE = {}
_MAX_BLENDER_FULL_CACHE = 8
_MAX_BLENDER_STAGE_CACHE = 24
_MAX_BLENDER_GN_STAGE_CACHE = 16


def _evict_blender_caches(norm_path):
    for k in [k for k in _BLENDER_FULL_LAYER_CACHE if k[0] == norm_path]:
        del _BLENDER_FULL_LAYER_CACHE[k]
    for k in [k for k in _BLENDER_STAGE_CACHE if k[0] == norm_path]:
        del _BLENDER_STAGE_CACHE[k]
    for k in [k for k in _BLENDER_GN_STAGE_CACHE if k[0] == norm_path]:
        del _BLENDER_GN_STAGE_CACHE[k]


def _apply_blender_materialx_to_layer(layer, extracted_materials, convert_procedurals=False):
    if not extracted_materials:
        return
    from pxr import Usd, UsdGeom, UsdShade, Tf
    stage = Usd.Stage.Open(layer)
    if not stage:
        return
    if not stage.GetDefaultPrim():
        root_prim = stage.GetPrimAtPath('/root') or next(iter(stage.GetPseudoRoot().GetChildren()), None)
        if root_prim:
            stage.SetDefaultPrim(root_prim)

    by_key = {}
    for mat_name, spec in extracted_materials.items():
        by_key[mat_name] = spec
        by_key[Tf.MakeValidIdentifier(mat_name)] = spec

    old_to_new = {}
    files = {}
    tex_idx = 0
    tex_fields = (
        ('baseColorTexture', 'baseColorTextureDependencyId'),
        ('roughnessTexture', 'roughnessTextureDependencyId'),
        ('metallicTexture', 'metallicTextureDependencyId'),
        ('normalTexture', 'normalTextureDependencyId'),
        ('bumpTexture', 'bumpTextureDependencyId'),
        ('emissionTexture', 'emissionTextureDependencyId'),
        ('opacityTexture', 'opacityTextureDependencyId'),
        ('transmissionTexture', 'transmissionTextureDependencyId'),
    )
    curve_mat_paths = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.BasisCurves) and prim.HasAPI(UsdShade.MaterialBindingAPI):
            bm = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if bm:
                curve_mat_paths.add(bm.GetPath())

    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdShade.Material):
            continue
        spec = by_key.get(prim.GetName())
        if not spec:
            continue
        settings = dict(spec)
        settings['name'] = prim.GetName()
        settings['_skipBinding'] = True
        for src_key, dep_key in tex_fields:
            fp = settings.pop(src_key, None)
            if fp and (UsdShade.UdimUtils.IsUdimIdentifier(fp) or os.path.isfile(fp)):
                dep_id = f'__bltex_{tex_idx}'
                tex_idx += 1
                files[dep_id] = fp
                settings[dep_key] = dep_id
        # Hair/groom materials (e.g. OctaneHairMaterial or MixShader with procedural Hair Info)
        # can extract with opacity=0.0 and no opacity map, making the entire groom invisible in RTX.
        if (
            (prim.GetPath() in curve_mat_paths or 'hair' in prim.GetName().lower())
            and float(settings.get('opacity', 1.0)) <= 0.01
            and not settings.get('opacityTextureDependencyId')
            and float(settings.get('transmission', 0.0)) <= 0.01
        ):
            settings['opacity'] = 1.0
        proc_sub = settings.pop('_proceduralSubgraph', None) if convert_procedurals else None
        try:
            new_mat = author_materialx(stage, settings, files, procedural_subgraph=proc_sub)
            old_to_new[prim.GetPath()] = new_mat
        except Exception as exc:
            print(f"[orchflow] MaterialX conversion skipped for {prim.GetName()}: {exc}", file=sys.stderr)

    if not old_to_new:
        return
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdShade.MaterialBindingAPI):
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full):
            direct = binding.GetDirectBinding(materialPurpose=purpose)
            target_mat = direct.GetMaterial()
            if target_mat and target_mat.GetPath() in old_to_new:
                binding.Bind(old_to_new[target_mat.GetPath()], materialPurpose=purpose)


_BLENDER_MATERIALX_EXTRACTOR = r"""
def _resolve_blender_udim(img, filepath):
    import re

    if not filepath:
        return None
    library = getattr(img, 'library', None)
    path = os.path.abspath(bpy.path.abspath(filepath, library=library))
    if '<UDIM>' in path:
        return path

    declared = {str(tile.number) for tile in getattr(img, 'tiles', ())}
    directory, filename = os.path.split(path)
    for match in reversed(list(re.finditer(r'(?<!\d)1\d{3}(?!\d)', filename))):
        if match.group() in declared:
            return os.path.join(directory, filename[:match.start()] + '<UDIM>' + filename[match.end():])
    return None


def _extract_blender_materials(target_scene, material_mode):
    if material_mode == 'off':
        return {}
    engine = (getattr(target_scene.render, 'engine', '') or '').lower()

    def _is_octane_node(n):
        return bool(n and (n.bl_idname.startswith(('Octane', 'ShaderNodeOct')) or n.type == 'CUSTOM' and any(
            k in n.bl_idname for k in ('Octane',)
        )))

    def _clamp01(v):
        return max(0.0, min(1.0, float(v)))

    def _to_rgb(val, default=(0.8, 0.8, 0.8)):
        try:
            if hasattr(val, '__len__') and not isinstance(val, str):
                if len(val) >= 3:
                    return [float(val[0]), float(val[1]), float(val[2])]
                if len(val) == 1:
                    x = float(val[0])
                    return [x, x, x]
            x = float(val)
            return [x, x, x]
        except Exception:
            return list(default)

    def _to_float(val, default=0.0):
        try:
            if hasattr(val, '__len__') and not isinstance(val, str):
                vals = [float(x) for x in val[:3]]
                return sum(vals) / max(len(vals), 1)
            return float(val)
        except Exception:
            return float(default)

    def _resolve_img_path(node):
        img = getattr(node, 'image', None)
        if not img:
            return None
        fp = getattr(img, 'filepath', '') or ''
        if '<UDIM>' in fp or getattr(img, 'source', None) == 'TILED':
            return _resolve_blender_udim(img, fp)
        if fp:
            try:
                abs_fp = os.path.abspath(bpy.path.abspath(fp, library=getattr(img, 'library', None)))
                if os.path.isfile(abs_fp):
                    return abs_fp
            except Exception:
                pass
        packed = getattr(img, 'packed_file', None)
        if packed is not None:
            try:
                import hashlib, tempfile
                data = packed.data
                if data:
                    shared_root = (os.environ.get('ORCHFLOW_SHARED_CACHE_DIR') or '').strip()
                    if not shared_root:
                        local_app = (os.environ.get('LOCALAPPDATA') or '').strip()
                        shared_root = os.path.join(local_app, 'Sublayer', 'cache') if local_app else os.path.join(tempfile.gettempdir(), 'sublayer_blender_cache')
                    tex_dir = os.path.join(shared_root, 'blender', 'packed_tex') if os.path.basename(shared_root) != 'sublayer_blender_cache' else os.path.join(shared_root, 'packed_tex')
                    os.makedirs(tex_dir, exist_ok=True)
                    fmt = (getattr(img, 'file_format', '') or 'PNG').lower()
                    ext = '.jpg' if fmt in ('jpeg', 'jpg') else ('.exr' if fmt == 'open_exr' else f'.{fmt}' if fmt.isalnum() else '.png')
                    digest = hashlib.sha256(data).hexdigest()[:20]
                    out_fp = os.path.join(tex_dir, f"{digest}{ext}")
                    if not os.path.isfile(out_fp):
                        with open(out_fp, 'wb') as f:
                            f.write(data)
                    return out_fp
            except Exception:
                pass
        return None

    def _find_texture_or_color(sock, visited=None, group_stack=()):
        if sock is None:
            return None, None
        if visited is None:
            visited = set()
        if not sock.is_linked:
            dv = getattr(sock, 'default_value', None)
            return None, dv
        link = sock.links[0]
        src_node = link.from_node
        if src_node.bl_idname == 'NodeGroupInput' and group_stack:
            outer = group_stack[-1]
            outer_sock = outer.inputs.get(link.from_socket.name)
            if outer_sock is not None:
                return _find_texture_or_color(outer_sock, visited, group_stack[:-1])
        visit_key = (src_node, getattr(link.from_socket, 'name', ''))
        if visit_key in visited:
            return None, None
        visited.add(visit_key)
        bid = src_node.bl_idname
        if bid == 'ShaderNodeGroup' and getattr(src_node, 'node_tree', None):
            out_n = next((n for n in src_node.node_tree.nodes if n.bl_idname == 'NodeGroupOutput'), None)
            if out_n:
                sock_name = getattr(link.from_socket, 'name', '')
                out_sock = out_n.inputs.get(sock_name) if sock_name else None
                if out_sock is None:
                    sock_id = getattr(link.from_socket, 'identifier', '')
                    out_sock = next((s for s in out_n.inputs if getattr(s, 'identifier', '') == sock_id), None)
                if out_sock is not None and out_sock.is_linked:
                    return _find_texture_or_color(out_sock, visited, group_stack + (src_node,))
        if bid in ('ShaderNodeTexImage', 'OctaneRGBImage', 'OctaneAlphaImage'):
            return _resolve_img_path(src_node), None
        if bid in ('OctaneRGBColor', 'OctaneRGBAColor'):
            return None, getattr(src_node, 'a_value', None) or (getattr(src_node.inputs[0], 'default_value', None) if src_node.inputs else None)
        if bid == 'OctaneGreyscaleColor':
            return None, getattr(src_node, 'a_value', None)
        fallback_val = None
        for cand_name in ('Color', 'Image', 'Input', 'Texture', 'A', 'B', 'Color1', 'Color2', 'Normal', 'Height'):
            for s in getattr(src_node, 'inputs', []):
                if s.name == cand_name and s.is_linked:
                    tex, val = _find_texture_or_color(s, visited, group_stack)
                    if tex:
                        return tex, val
                    if fallback_val is None and val is not None:
                        fallback_val = val
        for s in getattr(src_node, 'inputs', []):
            if s.is_linked and getattr(s, 'name', '') not in ('Fac', 'Factor'):
                tex, val = _find_texture_or_color(s, visited, group_stack)
                if tex:
                    return tex, val
                if fallback_val is None and val is not None:
                    fallback_val = val
        if fallback_val is not None:
            return None, fallback_val
        return None, getattr(sock, 'default_value', None)

    def _resolve_mix_factor(sock, group_stack=()):
        if sock is None:
            return 0.5
        if not sock.is_linked:
            return _to_float(getattr(sock, 'default_value', 0.5), 0.5)
        link = sock.links[0]
        src_node = link.from_node
        if src_node.bl_idname == 'NodeGroupInput' and group_stack:
            outer = group_stack[-1]
            outer_sock = outer.inputs.get(link.from_socket.name)
            if outer_sock is not None:
                return _resolve_mix_factor(outer_sock, group_stack[:-1])
        # When Factor is driven by an internal mask/texture/ramp network,
        # inputs[1] (s1) is the base shader and inputs[2] (s2) is the masked decal/overlay.
        return 0.0

    def _unwrap_shader(node, visited=None, group_stack=(), via_socket=None):
        if node is None:
            return None, 1.0, group_stack
        if visited is None:
            visited = set()
        visit_key = (node, getattr(via_socket, 'name', '') if via_socket is not None else '')
        if visit_key in visited:
            return None, 1.0, group_stack
        visited.add(visit_key)
        bid = node.bl_idname
        if bid == 'NodeGroupInput' and group_stack and via_socket is not None:
            outer = group_stack[-1]
            outer_sock = outer.inputs.get(via_socket.name)
            if outer_sock is not None and outer_sock.is_linked:
                l0 = outer_sock.links[0]
                return _unwrap_shader(l0.from_node, visited, group_stack[:-1], l0.from_socket)
            return None, 1.0, group_stack
        if bid == 'NodeReroute':
            socket = node.inputs[0]
            if socket.is_linked:
                link = socket.links[0]
                return _unwrap_shader(link.from_node, visited, group_stack, link.from_socket)
            return None, 1.0, group_stack
        if bid == 'ShaderNodeGroup' and getattr(node, 'node_tree', None):
            outputs = [n for n in node.node_tree.nodes if n.bl_idname == 'NodeGroupOutput']
            out = next((n for n in outputs if n.is_active_output), outputs[0] if outputs else None)
            if out is not None and via_socket is not None:
                socket = next((s for s in out.inputs if s.identifier == via_socket.identifier), None)
                if socket is None:
                    socket = out.inputs.get(via_socket.name)
                if socket is not None and socket.is_linked:
                    link = socket.links[0]
                    return _unwrap_shader(link.from_node, visited, group_stack + (node,), link.from_socket)
            return None, 1.0, group_stack
        if bid == 'ShaderNodeAddShader':
            l1 = node.inputs[0].links[0] if len(node.inputs) > 0 and node.inputs[0].is_linked else None
            l2 = node.inputs[1].links[0] if len(node.inputs) > 1 and node.inputs[1].is_linked else None
            for cand_l in (l1, l2):
                if cand_l is not None:
                    sub, op, gs = _unwrap_shader(cand_l.from_node, set(visited), group_stack, cand_l.from_socket)
                    if sub is not None and getattr(sub, 'bl_idname', '') != 'NodeUndefined':
                        return sub, op, gs
            return None, 1.0, group_stack
        if bid == 'ShaderNodeMixShader':
            fac = _resolve_mix_factor(node.inputs[0] if len(node.inputs) > 0 else None, group_stack)
            l1 = node.inputs[1].links[0] if len(node.inputs) > 1 and node.inputs[1].is_linked else None
            l2 = node.inputs[2].links[0] if len(node.inputs) > 2 and node.inputs[2].is_linked else None
            s1 = l1.from_node if l1 else None
            s2 = l2.from_node if l2 else None
            if s1 and s1.bl_idname == 'ShaderNodeBsdfTransparent' and l2:
                sub, op, gs = _unwrap_shader(s2, visited, group_stack, l2.from_socket)
                return sub, min(op, _clamp01(fac)), gs
            if s2 and s2.bl_idname == 'ShaderNodeBsdfTransparent' and l1:
                sub, op, gs = _unwrap_shader(s1, visited, group_stack, l1.from_socket)
                return sub, min(op, _clamp01(1.0 - fac)), gs
            pick_l = l2 if (l2 and (fac >= 0.5 or not l1)) else l1
            if not pick_l:
                return None, 1.0, group_stack
            return _unwrap_shader(pick_l.from_node, visited, group_stack, pick_l.from_socket)
        if bid == 'OctaneMixMaterial':
            amt = _resolve_mix_factor(node.inputs.get('Amount'), group_stack)
            l1 = node.inputs['First material'].links[0] if node.inputs.get('First material') and node.inputs['First material'].is_linked else None
            l2 = node.inputs['Second material'].links[0] if node.inputs.get('Second material') and node.inputs['Second material'].is_linked else None
            pick_l = l2 if (l2 and (amt >= 0.5 or not l1)) else l1
            if not pick_l:
                return None, 1.0, group_stack
            return _unwrap_shader(pick_l.from_node, visited, group_stack, pick_l.from_socket)
        return node, 1.0, group_stack

    def _pick_output(nt):
        outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial' and n.inputs.get('Surface') and n.inputs['Surface'].is_linked]
        if not outs:
            return None
        prefer_octane = (material_mode == 'octane') or (material_mode == 'auto' and 'octane' in engine)
        def _score(o):
            tgt = getattr(o, 'target', 'ALL') or 'ALL'
            l0 = o.inputs['Surface'].links[0]
            src, _, _ = _unwrap_shader(l0.from_node, None, (), l0.from_socket)
            if src is None or getattr(src, 'bl_idname', '') == 'NodeUndefined':
                return (99, 0 if getattr(o, 'is_active_output', False) else 1)
            is_oct = _is_octane_node(src)
            if prefer_octane:
                if tgt == 'OCTANE' or is_oct:
                    return (0 if tgt == 'OCTANE' else 1, 0 if getattr(o, 'is_active_output', False) else 1)
                return (3, 0 if getattr(o, 'is_active_output', False) else 1)
            else:
                if not is_oct and tgt in ('CYCLES', 'EEVEE', 'ALL'):
                    return (0 if tgt == 'CYCLES' else (1 if tgt == 'EEVEE' else 2), 0 if getattr(o, 'is_active_output', False) else 1)
                return (3, 0 if getattr(o, 'is_active_output', False) else 1)
        outs.sort(key=_score)
        return outs[0]

    def _extract_octane_medium(med_sock, group_stack=()):
        if not med_sock or not med_sock.is_linked:
            return {}
        mnode = med_sock.links[0].from_node
        mbid = mnode.bl_idname
        if mbid not in ('OctaneRandomWalk', 'OctaneScattering', 'OctaneAbsorption'):
            return {}
        out = {'subsurface': 0.65, 'subsurfaceScale': 0.02}
        albedo_s = mnode.inputs.get('Albedo') or mnode.inputs.get('Scattering') or mnode.inputs.get('Absorption')
        if albedo_s:
            tex, val = _find_texture_or_color(albedo_s, None, group_stack)
            if tex:
                out['baseColorTexture'] = tex
                out['baseColor'] = [0.85, 0.72, 0.65]
                out['subsurfaceColor'] = [0.85, 0.72, 0.65]
            elif val is not None:
                out['subsurfaceColor'] = _to_rgb(val, (1.0, 0.75, 0.65))
        rad_s = mnode.inputs.get('Radius')
        if rad_s and not rad_s.is_linked and getattr(rad_s, 'default_value', None) is not None:
            out['subsurfaceRadius'] = _to_rgb(rad_s.default_value, (1.0, 0.35, 0.2))
        dens_s = mnode.inputs.get('Density')
        if dens_s and not dens_s.is_linked and getattr(dens_s, 'default_value', None) is not None:
            d = _to_float(dens_s.default_value, 100.0)
            if d > 0:
                out['subsurfaceScale'] = round(max(0.001, min(0.05, 1.0 / max(d, 1.0))), 4)
        return out

    results = {}
    for mat in bpy.data.materials:
        if mat.name in results and getattr(mat, 'library', None) is not None:
            continue
        if not mat.use_nodes or not mat.node_tree:
            continue
        out_node = _pick_output(mat.node_tree)
        if not out_node:
            continue
        l0_main = out_node.inputs['Surface'].links[0]
        shader, mix_opacity, group_stack = _unwrap_shader(l0_main.from_node, None, (), l0_main.from_socket)
        if not shader:
            continue
        bid = shader.bl_idname
        inps = shader.inputs
        d = {'name': mat.name, 'opacity': mix_opacity}

        def _set_color_or_tex(sock_name, color_key, tex_key, default=(0.8, 0.8, 0.8)):
            s = inps.get(sock_name)
            if not s:
                return
            tex, val = _find_texture_or_color(s, None, group_stack)
            if tex:
                d[tex_key] = tex
            if val is not None:
                d[color_key] = _to_rgb(val, default)

        def _set_float_or_tex(sock_name, val_key, tex_key=None, default=0.0, scale=1.0):
            s = inps.get(sock_name)
            if not s:
                return
            tex, val = _find_texture_or_color(s, None, group_stack)
            if tex and tex_key:
                d[tex_key] = tex
            if val is not None:
                d[val_key] = _clamp01(_to_float(val, default) * scale) if scale == 1.0 and val_key in ('metalness', 'roughness', 'coat', 'coatRoughness', 'sheen', 'sheenRoughness', 'transmission', 'subsurface', 'opacity') else float(_to_float(val, default)) * scale

        if bid == 'ShaderNodeBsdfPrincipled':
            _set_color_or_tex('Base Color', 'baseColor', 'baseColorTexture', (0.8, 0.8, 0.8))
            _set_float_or_tex('Metallic', 'metalness', 'metallicTexture', 0.0)
            _set_float_or_tex('Roughness', 'roughness', 'roughnessTexture', 0.5)
            _set_float_or_tex('Specular IOR Level', 'specular', None, 0.5)
            _set_color_or_tex('Specular Tint', 'specularColor', None, (1.0, 1.0, 1.0))
            _set_float_or_tex('IOR', 'specularIor', None, 1.45)
            _set_float_or_tex('Alpha', 'opacity', 'opacityTexture', mix_opacity)
            _set_float_or_tex('Coat Weight', 'coat', None, 0.0)
            _set_float_or_tex('Coat Roughness', 'coatRoughness', None, 0.1)
            _set_color_or_tex('Coat Tint', 'coatColor', None, (1.0, 1.0, 1.0))
            _set_float_or_tex('Sheen Weight', 'sheen', None, 0.0)
            _set_float_or_tex('Sheen Roughness', 'sheenRoughness', None, 0.5)
            _set_color_or_tex('Sheen Tint', 'sheenColor', None, (1.0, 1.0, 1.0))
            _set_float_or_tex('Transmission Weight', 'transmission', 'transmissionTexture', 0.0)
            if 'transmission' not in d:
                _set_float_or_tex('Transmission', 'transmission', 'transmissionTexture', 0.0)
            if d.get('transmission', 0.0) > 0.5 and (d.get('specularIor', 1.45) < 1.15 or any(k in mat.name.lower() for k in ('eye', 'tear', 'cornea', 'shell', 'cartilage', 'saliva', 'lacrimal'))):
                d['thinWalled'] = True
            _set_float_or_tex('Subsurface Weight', 'subsurface', None, 0.0)
            _set_float_or_tex('Subsurface Scale', 'subsurfaceScale', None, 0.05)
            if inps.get('Subsurface Radius') and not inps['Subsurface Radius'].is_linked:
                d['subsurfaceRadius'] = _to_rgb(inps['Subsurface Radius'].default_value, (1.0, 0.2, 0.1))
            if 'baseColor' in d:
                d['subsurfaceColor'] = list(d['baseColor'])
            em_str = _to_float(getattr(inps.get('Emission Strength'), 'default_value', 0.0), 0.0) if inps.get('Emission Strength') else 0.0
            _set_color_or_tex('Emission Color', 'emissionColor', 'emissionTexture', (0.0, 0.0, 0.0))
            em_col = d.get('emissionColor', [0.0, 0.0, 0.0])
            if em_str > 0 and (max(em_col) > 0 or 'emissionTexture' in d):
                d['emission'] = em_str
            if 'baseColorTexture' not in d and 'emissionTexture' in d and (not inps.get('Base Color') or not inps['Base Color'].is_linked):
                d['baseColorTexture'] = d['emissionTexture']
                d['baseColor'] = [1.0, 1.0, 1.0]
            _set_float_or_tex('Normal', '__unused_norm', 'normalTexture', 0.0)
            d.pop('__unused_norm', None)
            proc_sub = _extract_blender_procedural_graph([
                (inps.get('Base Color'), 'base_color', 'replace'),
                (inps.get('Metallic'), 'metalness', 'replace'),
                (inps.get('Roughness'), 'specular_roughness', 'replace'),
                (inps.get('Specular IOR Level'), 'specular', 'replace'),
                (inps.get('Coat Weight'), 'coat', 'replace'),
                (inps.get('Coat Roughness'), 'coat_roughness', 'replace'),
                (inps.get('Emission Color'), 'emission_color', 'replace'),
                (inps.get('Normal'), 'normal', 'replace'),
            ], group_stack)
            if proc_sub:
                d['_proceduralSubgraph'] = proc_sub
            results[mat.name] = d
        elif bid == 'ShaderNodeBsdfHairPrincipled':
            mel = _to_float(getattr(inps.get('Melanin'), 'default_value', 0.8), 0.8) if inps.get('Melanin') else 0.8
            _set_color_or_tex('Color', 'baseColor', 'baseColorTexture', (0.04, 0.03, 0.025))
            if 'baseColor' not in d or d['baseColor'] == [0.0, 0.0, 0.0]:
                v = max(0.015, (1.0 - mel) ** 2 * 0.45)
                d['baseColor'] = [v, v * 0.78, v * 0.65]
            _set_float_or_tex('Roughness', 'roughness', None, 0.35)
            _set_float_or_tex('IOR', 'specularIor', None, 1.55)
            _set_float_or_tex('Coat', 'coat', None, 0.6)
            d['coatRoughness'] = 0.12
            d['subsurface'] = 0.15
            d['subsurfaceScale'] = 0.005
            d['subsurfaceColor'] = list(d.get('baseColor', [0.1, 0.08, 0.06]))
            results[mat.name] = d
        elif bid == 'OctaneUniversalMaterial':
            _set_color_or_tex('Albedo', 'baseColor', 'baseColorTexture', (0.8, 0.8, 0.8))
            _set_float_or_tex('Metallic', 'metalness', 'metallicTexture', 0.0)
            _set_float_or_tex('Roughness', 'roughness', 'roughnessTexture', 0.4)
            _set_float_or_tex('Specular', 'specular', None, 0.5)
            _set_float_or_tex('Dielectric IOR', 'specularIor', None, 1.5)
            _set_float_or_tex('Opacity', 'opacity', 'opacityTexture', mix_opacity)
            _set_color_or_tex('Coating', 'coatColor', None, (0.0, 0.0, 0.0))
            if 'coatColor' in d:
                d['coat'] = _clamp01(max(d['coatColor']))
            _set_float_or_tex('Coating roughness', 'coatRoughness', None, 0.1)
            _set_color_or_tex('Sheen', 'sheenColor', None, (0.0, 0.0, 0.0))
            if 'sheenColor' in d:
                d['sheen'] = _clamp01(max(d['sheenColor']))
            _set_float_or_tex('Sheen roughness', 'sheenRoughness', None, 0.3)
            if inps.get('Transmission') and (inps['Transmission'].is_linked or getattr(inps['Transmission'], 'default_value', None) is not None):
                _set_color_or_tex('Transmission', 'transmissionColor', 'transmissionTexture', (1.0, 1.0, 1.0))
                tc = d.get('transmissionColor', [0.0, 0.0, 0.0])
                d['transmission'] = 1.0 if 'transmissionTexture' in d else _clamp01(max(tc))
                thin_sock = inps.get('Thin wall') or inps.get('Fake shadows')
                if d['transmission'] > 0.5 and (
                    (thin_sock is not None and bool(getattr(thin_sock, 'default_value', False)))
                    or d.get('specularIor', 1.5) < 1.15
                    or any(k in mat.name.lower() for k in ('eye', 'tear', 'cornea', 'shell', 'cartilage', 'saliva', 'lacrimal'))
                ):
                    d['thinWalled'] = True
            med = _extract_octane_medium(inps.get('Medium'), group_stack)
            if 'baseColorTexture' in d and 'baseColorTexture' in med:
                med.pop('baseColorTexture', None)
            d.update(med)
            if med.get('subsurface'):
                d['transmission'] = 0.0
                d.pop('transmissionTexture', None)
            if 'baseColorTexture' in d and d.get('baseColor') == [0.0, 0.0, 0.0]:
                d['baseColor'] = [0.8, 0.8, 0.8]
            if 'subsurface' in d and 'baseColor' in d:
                d['subsurfaceColor'] = list(d['baseColor'])
            if inps.get('Normal') and inps['Normal'].is_linked:
                tex, _ = _find_texture_or_color(inps['Normal'], None, group_stack)
                if tex:
                    d['normalTexture'] = tex
            elif inps.get('Bump') and inps['Bump'].is_linked:
                tex, _ = _find_texture_or_color(inps['Bump'], None, group_stack)
                if tex:
                    d['bumpTexture'] = tex
            proc_sub = _extract_blender_procedural_graph([
                (inps.get('Albedo'), 'base_color', 'replace'),
                (inps.get('Metallic'), 'metalness', 'replace'),
                (inps.get('Roughness'), 'specular_roughness', 'replace'),
                (inps.get('Specular'), 'specular', 'replace'),
                (inps.get('Coating roughness'), 'coat_roughness', 'replace'),
                (inps.get('Bump'), 'normal', 'bump_normal'),
                (inps.get('Normal'), 'normal', 'replace'),
            ], group_stack)
            if proc_sub:
                d['_proceduralSubgraph'] = proc_sub
            results[mat.name] = d
        elif bid == 'OctaneGlossyMaterial':
            _set_color_or_tex('Diffuse', 'baseColor', 'baseColorTexture', (0.7, 0.7, 0.7))
            _set_float_or_tex('Specular', 'specular', None, 0.8)
            _set_float_or_tex('Roughness', 'roughness', 'roughnessTexture', 0.1)
            _set_float_or_tex('Index of refraction', 'specularIor', None, 1.45)
            _set_float_or_tex('Opacity', 'opacity', 'opacityTexture', mix_opacity)
            _set_color_or_tex('Sheen', 'sheenColor', None, (0.0, 0.0, 0.0))
            if 'sheenColor' in d:
                d['sheen'] = _clamp01(max(d['sheenColor']))
            _set_float_or_tex('Sheen Roughness', 'sheenRoughness', None, 0.2)
            if inps.get('Normal') and inps['Normal'].is_linked:
                tex, _ = _find_texture_or_color(inps['Normal'])
                if tex:
                    d['normalTexture'] = tex
            proc_sub = _extract_blender_procedural_graph([
                (inps.get('Diffuse'), 'base_color', 'replace'),
                (inps.get('Roughness'), 'specular_roughness', 'replace'),
                (inps.get('Specular'), 'specular', 'replace'),
                (inps.get('Bump'), 'normal', 'bump_normal'),
                (inps.get('Normal'), 'normal', 'replace'),
            ], group_stack)
            if proc_sub:
                d['_proceduralSubgraph'] = proc_sub
            results[mat.name] = d
        elif bid == 'OctaneDiffuseMaterial':
            _set_color_or_tex('Diffuse', 'baseColor', 'baseColorTexture', (0.7, 0.7, 0.7))
            _set_float_or_tex('Roughness', 'roughness', 'roughnessTexture', 0.8)
            d['specular'] = 0.05
            _set_float_or_tex('Opacity', 'opacity', 'opacityTexture', mix_opacity)
            d.update(_extract_octane_medium(inps.get('Medium'), group_stack))
            proc_sub = _extract_blender_procedural_graph([
                (inps.get('Diffuse'), 'base_color', 'replace'),
                (inps.get('Roughness'), 'specular_roughness', 'replace'),
                (inps.get('Bump'), 'normal', 'bump_normal'),
                (inps.get('Normal'), 'normal', 'replace'),
            ], group_stack)
            if proc_sub:
                d['_proceduralSubgraph'] = proc_sub
            results[mat.name] = d
        elif bid == 'OctaneSpecularMaterial':
            _set_color_or_tex('Reflection', 'specularColor', None, (1.0, 1.0, 1.0))
            _set_color_or_tex('Transmission', 'transmissionColor', None, (1.0, 1.0, 1.0))
            d['transmission'] = 1.0
            d['baseColor'] = [1.0, 1.0, 1.0]
            _set_float_or_tex('Roughness', 'roughness', 'roughnessTexture', 0.02)
            _set_float_or_tex('Index of refraction', 'specularIor', None, 1.45)
            _set_float_or_tex('Opacity', 'opacity', 'opacityTexture', mix_opacity)
            d.update(_extract_octane_medium(inps.get('Medium'), group_stack))
            d['subsurface'] = 0.0
            thin_sock = inps.get('Thin wall') or inps.get('Fake shadows')
            if (
                (thin_sock is not None and bool(getattr(thin_sock, 'default_value', False)))
                or d.get('specularIor', 1.45) < 1.15
                or any(k in mat.name.lower() for k in ('eye', 'tear', 'cornea', 'shell', 'cartilage', 'saliva', 'lacrimal'))
            ):
                d['thinWalled'] = True
            results[mat.name] = d
        elif bid == 'ShaderNodeBsdfGlass':
            _set_color_or_tex('Color', 'transmissionColor', 'transmissionTexture', (1.0, 1.0, 1.0))
            d['transmission'] = 1.0
            d['baseColor'] = list(d.get('transmissionColor', [1.0, 1.0, 1.0]))
            _set_float_or_tex('Roughness', 'roughness', 'roughnessTexture', 0.0)
            _set_float_or_tex('IOR', 'specularIor', None, 1.45)
            d['opacity'] = mix_opacity
            if d.get('specularIor', 1.45) < 1.15 or any(k in mat.name.lower() for k in ('eye', 'tear', 'cornea', 'shell', 'cartilage', 'saliva', 'lacrimal')):
                d['thinWalled'] = True
            results[mat.name] = d
        elif bid == 'ShaderNodeBsdfTransparent':
            _set_color_or_tex('Color', 'transmissionColor', 'transmissionTexture', (1.0, 1.0, 1.0))
            d['transmission'] = 1.0
            d['baseColor'] = [1.0, 1.0, 1.0]
            d['roughness'] = 0.0
            d['specular'] = 0.0
            d['specularIor'] = 1.0
            d['opacity'] = 0.0
            d['thinWalled'] = True
            results[mat.name] = d
        elif bid == 'OctaneHairMaterial':
            mel = _to_float(getattr(inps.get('Melanin'), 'default_value', 0.8), 0.8) if inps.get('Melanin') else 0.8
            _set_color_or_tex('Albedo', 'baseColor', 'baseColorTexture', (0.04, 0.03, 0.025))
            if 'baseColor' not in d or d['baseColor'] == [1.0, 1.0, 1.0]:
                v = max(0.015, (1.0 - mel) ** 2 * 0.45)
                d['baseColor'] = [v, v * 0.78, v * 0.65]
            _set_float_or_tex('Longitudinal roughness', 'roughness', None, 0.2)
            _set_float_or_tex('Index of refraction', 'specularIor', None, 1.55)
            _set_float_or_tex('Opacity', 'opacity', 'opacityTexture', mix_opacity)
            if float(d.get('opacity', 1.0)) <= 0.01 and not d.get('opacityTexture'):
                d['opacity'] = 1.0
            d['coat'] = 0.55
            d['coatRoughness'] = 0.12
            d['subsurface'] = 0.15
            d['subsurfaceScale'] = 0.005
            d['subsurfaceColor'] = list(d['baseColor'])
            results[mat.name] = d
    return results
"""


def _blender_disk_cache_paths(norm_path, mtime, size, export_skeletons=False, scene_name=None, *, collection_instances=False):
    import hashlib
    cache_dir = _shared_cache_dir('blender')
    path_hash = hashlib.sha256(norm_path.encode('utf-8')).hexdigest()[:12]
    skel_tag = 'skel1' if export_skeletons else 'skel0'
    cache_version = 'v15-instance-folder' if collection_instances else 'v15-expanded-folder'
    key = hashlib.sha256(f"{norm_path}|{mtime}|{size}|{cache_version}|{skel_tag}|{scene_name!r}".encode('utf-8')).hexdigest()[:24]
    return cache_dir, os.path.join(cache_dir, f"{path_hash}_{key}.usdc"), os.path.join(cache_dir, f"{path_hash}_{key}.json")


def _blender_mtlx_disk_cache_path(disk_usdc, material_mode, convert_procedurals):
    base = disk_usdc[:-5] if disk_usdc.endswith('.usdc') else disk_usdc
    return f"{base}_mtlx_v1_{material_mode}_p{int(bool(convert_procedurals))}.usdc"


def _remove_blender_mtlx_disk_caches(disk_usdc):
    base = disk_usdc[:-5] if disk_usdc.endswith('.usdc') else disk_usdc
    cache_dir = os.path.dirname(base)
    prefix = os.path.basename(base) + '_mtlx_'
    if not os.path.isdir(cache_dir):
        return
    try:
        for entry in os.listdir(cache_dir):
            if entry.startswith(prefix) and entry.endswith('.usdc'):
                try:
                    os.remove(os.path.join(cache_dir, entry))
                except OSError:
                    pass
    except OSError:
        pass


def _blender_extraction_estimate(seconds):
    low = max(1, round(seconds * 0.65))
    high = max(low + 1, round(seconds * 1.5))
    return f"roughly {low}â€“{high} s"


def _report_blender_scene_estimate(size):
    objects = max(0, int(size["objects"]))
    faces = max(0, int(size["faces"]))
    modifiers = max(0, int(size["modifiers"]))
    frames = max(1, int(size["frames"]))
    seconds = 2 + objects / 150 + faces / 120_000 + modifiers / 40
    if size["materials"]:
        seconds += 2 + objects / 100
    seconds += (frames - 1) * (0.02 + objects / 2500 + faces / 3_000_000)
    report_status(f"Blender: Extracting scene ({objects:,} objects, {faces:,} faces) Â· {_blender_extraction_estimate(seconds)}")


def _run_blender_extract_process(cmd, payload, timeout_seconds=240.0):
    import subprocess
    import threading
    import time

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=0x08000000 if os.name == 'nt' else 0,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    stdout_lines = []
    stderr_lines = []
    success_event = threading.Event()

    def _read_stdout():
        try:
            for line in iter(proc.stdout.readline, ''):
                stdout_lines.append(line)
                if line.startswith("ORCHFLOW_BLENDER_SCENE_SIZE:"):
                    try:
                        _report_blender_scene_estimate(json.loads(line.partition(":")[2]))
                    except (ValueError, TypeError, KeyError, OverflowError):
                        pass
                elif line.startswith("ORCHFLOW_BLENDER_PHASE:"):
                    report_status("Blender: " + line.partition(":")[2].strip())
                if 'ORCHFLOW_BLENDER_EXPORT:SUCCESS' in line:
                    success_event.set()
        except Exception:
            pass

    def _read_stderr():
        try:
            for line in iter(proc.stderr.readline, ''):
                stderr_lines.append(line)
        except Exception:
            pass

    stdout_thread = threading.Thread(target=_read_stdout, daemon=True)
    stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
    stdout_thread.start()
    stderr_thread.start()

    try:
        if proc.stdin is not None:
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        deadline = time.monotonic() + float(timeout_seconds)
        while True:
            if success_event.wait(timeout=0.05):
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                stdout_thread.join(timeout=0.5)
                stderr_thread.join(timeout=0.2)
                return 0, "".join(stdout_lines), "".join(stderr_lines)

            if proc.poll() is not None:
                stdout_thread.join(timeout=2.0)
                stderr_thread.join(timeout=1.0)
                rc = 0 if success_event.is_set() else proc.returncode
                return rc, "".join(stdout_lines), "".join(stderr_lines)

            if time.monotonic() > deadline:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
                stdout_thread.join(timeout=0.5)
                stderr_thread.join(timeout=0.5)
                raise RuntimeError(
                    f"Blender headless extraction timed out after {int(timeout_seconds)}s: "
                    f"{''.join(stderr_lines)[-1000:]} {''.join(stdout_lines)[-1000:]}"
                )
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


@contextmanager
def _blender_cache_lock(cache_path, blend_path):
    """Serialize one shared extraction across inspection and viewport processes.

    The OS releases the lock if a cancelled viewport terminates its worker.
    Keep the lock file itself so another process always locks the same inode.
    """
    import errno
    import time

    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        stream = open(cache_path + '.lock', 'a+b')
    except OSError:
        # An unwritable optional cache must not prevent an in-memory import.
        yield
        return

    with stream:
        if os.name == 'nt':
            import msvcrt
            def acquire():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            def release():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            def release():
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

        waiting_since = None
        while True:
            try:
                acquire()
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if waiting_since is None:
                    waiting_since = time.monotonic()
                    report_status(f"Blender: Waiting for another worker extracting {os.path.basename(blend_path)}...")
                elif time.monotonic() - waiting_since >= 300:
                    raise RuntimeError(f"Timed out waiting for the shared Blender extraction of {os.path.basename(blend_path)}") from error
                time.sleep(0.1)
        try:
            yield
        finally:
            release()


def _get_or_extract_full_blender_layer(blend_path, mtime, selected_objects=None, reload=False, material_mode='off', est_seconds=None, convert_procedurals=False, export_skeletons=False, scene_name=None):
    material_mode = material_mode if material_mode in ('off', 'auto', 'octane', 'cycles') else 'off'
    export_skeletons = bool(export_skeletons)
    norm_path = os.path.normcase(os.path.abspath(blend_path))
    file_size = os.path.getsize(blend_path) if os.path.isfile(blend_path) else 0
    # Collection instances share a static mesh snapshot. Material conversion
    # currently edits mesh bindings directly, so it needs editable mesh prims.
    collection_instances = not export_skeletons and material_mode == 'off'
    cache_dir, disk_usdc, disk_json = _blender_disk_cache_paths(
        norm_path, mtime, file_size, export_skeletons=export_skeletons,
        scene_name=scene_name, collection_instances=collection_instances,
    )
    # Check the shared USD and metadata only after obtaining the lock. A worker
    # arriving during a cold import can reuse the completed extraction instead
    # of launching Blender and racing the cache publication.
    with _blender_cache_lock(disk_usdc, blend_path):
        return _get_or_extract_full_blender_layer_locked(
            blend_path, mtime, selected_objects, reload, material_mode,
            est_seconds, convert_procedurals, export_skeletons, scene_name,
            norm_path, collection_instances, cache_dir, disk_usdc, disk_json,
        )


def _get_or_extract_full_blender_layer_locked(
    blend_path, mtime, selected_objects, reload, material_mode, est_seconds,
    convert_procedurals, export_skeletons, scene_name, norm_path,
    collection_instances, cache_dir, disk_usdc, disk_json,
):
    import os, tempfile, subprocess, json
    from pxr import Sdf, UsdShade, UsdUtils
    if reload:
        _evict_blender_caches(norm_path)
        _remove_blender_mtlx_disk_caches(disk_usdc)
        for p in (disk_usdc, disk_json):
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
    else:
        for k in [k for k in _BLENDER_FULL_LAYER_CACHE if k[0] == norm_path and k[1] != mtime]:
            del _BLENDER_FULL_LAYER_CACHE[k]
        for k in [k for k in _BLENDER_STAGE_CACHE if k[0] == norm_path and k[1] != mtime]:
            del _BLENDER_STAGE_CACHE[k]

    def _materialize_mode(raw_entry):
        raw_layer = raw_entry["raw_layer"]
        mat_bundles = raw_entry.get("mat_bundles") or {}
        mat_cache = raw_entry.setdefault("mat_layers", {})
        mkey = (material_mode, bool(convert_procedurals))
        if mkey in mat_cache:
            layer = mat_cache[mkey]
        elif material_mode == 'off' or not mat_bundles.get(material_mode):
            layer = raw_layer
        else:
            mtlx_disk_path = _blender_mtlx_disk_cache_path(disk_usdc, material_mode, convert_procedurals)
            layer = None
            if not reload and os.path.isfile(mtlx_disk_path):
                try:
                    cached_mtlx = Sdf.Layer.FindOrOpen(mtlx_disk_path)
                    if cached_mtlx:
                        _touch_cache_file(mtlx_disk_path)
                        report_status(f"Blender: Loading cached MaterialX layer for {os.path.basename(blend_path)}...")
                        layer = cached_mtlx
                except Exception:
                    try:
                        os.remove(mtlx_disk_path)
                    except OSError:
                        pass
            if layer is None:
                layer = Sdf.Layer.CreateAnonymous('blender_mtlx.usdc')
                layer.TransferContent(raw_layer)
                extracted_materials = mat_bundles.get(material_mode) or {}
                if extracted_materials:
                    report_status(f"Blender: Converting {len(extracted_materials)} material(s) to MaterialX...")
                    _apply_blender_materialx_to_layer(layer, extracted_materials, convert_procedurals=convert_procedurals)
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    tmp_m = f"{mtlx_disk_path[:-5]}.tmp.{os.getpid()}.usdc"
                    if layer.Export(tmp_m):
                        os.replace(tmp_m, mtlx_disk_path)
                        _prune_disk_caches(keep_paths=(disk_usdc, disk_json, mtlx_disk_path))
                except Exception:
                    pass
                finally:
                    tmp_m = f"{mtlx_disk_path[:-5]}.tmp.{os.getpid()}.usdc"
                    if os.path.exists(tmp_m):
                        try:
                            os.remove(tmp_m)
                        except OSError:
                            pass
            mat_cache[mkey] = layer
        return {
            "layer": layer,
            "scene": raw_entry["scene"],
            "scene_objects": raw_entry["scene_objects"],
            "default_visible": raw_entry["default_visible"],
        }

    def _obj_present(name: str, obj_set: set[str]) -> bool:
        if name in obj_set:
            return True
        inst_prefix = f"{name}__inst_"
        return any(o.startswith(inst_prefix) for o in obj_set)

    # Key includes both the resolved scene and the requested scene (None means
    # automatic selection). Never reuse a different scene's shared objects.
    cache_settings = (export_skeletons, scene_name, collection_instances)
    matching_keys = [
        k for k in _BLENDER_FULL_LAYER_CACHE
        if k[:2] == (norm_path, mtime) and k[3:] == cache_settings
    ]
    if matching_keys:
        if not selected_objects:
            k = matching_keys[-1]
            raw_entry = _BLENDER_FULL_LAYER_CACHE.pop(k)
            if material_mode == 'off' or raw_entry.get("has_materials"):
                _BLENDER_FULL_LAYER_CACHE[k] = raw_entry
                return _materialize_mode(raw_entry)
        else:
            sel_set = set(str(x) for x in selected_objects)
            best_k = max(matching_keys, key=lambda k: sum(1 for x in sel_set if _obj_present(x, _BLENDER_FULL_LAYER_CACHE[k]["scene_objects"])))
            if all(_obj_present(x, _BLENDER_FULL_LAYER_CACHE[best_k]["scene_objects"]) for x in sel_set):
                raw_entry = _BLENDER_FULL_LAYER_CACHE.pop(best_k)
                if material_mode == 'off' or raw_entry.get("has_materials"):
                    _BLENDER_FULL_LAYER_CACHE[best_k] = raw_entry
                    return _materialize_mode(raw_entry)

    prev_entry = None
    if not reload and matching_keys:
        k = matching_keys[-1]
        cand = _BLENDER_FULL_LAYER_CACHE.get(k)
        if cand and (material_mode == 'off' or cand.get("has_materials")):
            prev_entry = cand

    read_usdc, read_json = disk_usdc, disk_json
    if not reload and not (os.path.isfile(read_usdc) and os.path.isfile(read_json)):
        legacy_dir = os.path.join(tempfile.gettempdir(), 'sublayer_blender_cache')
        leg_u = os.path.join(legacy_dir, os.path.basename(disk_usdc))
        leg_j = os.path.join(legacy_dir, os.path.basename(disk_json))
        if os.path.isfile(leg_u) and os.path.isfile(leg_j):
            read_usdc, read_json = leg_u, leg_j

    if not reload and os.path.isfile(read_usdc) and os.path.isfile(read_json):
        try:
            with open(read_json, 'r', encoding='utf-8') as f:
                cached = json.load(f)
            cached_objs = set(cached.get("sceneObjects") or [])
            has_mats = bool(cached.get("hasMaterials"))
            if scene_name and cached.get('scene') != scene_name:
                raise ValueError('Cached Blender layer belongs to a different scene')
            sel_ok = (not selected_objects) or all(_obj_present(str(x), cached_objs) for x in selected_objects)
            if (sel_ok or prev_entry is None) and (material_mode == 'off' or has_mats):
                disk_layer = Sdf.Layer.FindOrOpen(read_usdc)
                if disk_layer:
                    _touch_cache_file(read_usdc)
                    _touch_cache_file(read_json)
                    raw_entry = {
                        "raw_layer": disk_layer,
                        "mat_bundles": cached.get("matBundles") or {},
                        "has_materials": has_mats,
                        "scene": str(cached.get("scene") or ""),
                        "scene_objects": cached_objs,
                        "default_visible": list(cached.get("defaultVisible") or []),
                    }
                    if sel_ok:
                        report_status(f"Blender: Loading cached scene layer for {os.path.basename(blend_path)}...")
                        full_key = (norm_path, mtime, raw_entry["scene"], *cache_settings)
                        while len(_BLENDER_FULL_LAYER_CACHE) >= _MAX_BLENDER_FULL_CACHE:
                            _BLENDER_FULL_LAYER_CACHE.pop(next(iter(_BLENDER_FULL_LAYER_CACHE)))
                        _BLENDER_FULL_LAYER_CACHE[full_key] = raw_entry
                        return _materialize_mode(raw_entry)
                    prev_entry = raw_entry
        except Exception:
            pass

    extract_objects = selected_objects
    if prev_entry is not None and selected_objects:
        missing_objs = sorted(x for x in set(str(x) for x in selected_objects) if not _obj_present(x, prev_entry["scene_objects"]))
        if missing_objs:
            extract_objects = missing_objs

    requested_scene = scene_name
    blender_exe = find_blender_executable()
    if not blender_exe:
        raise ValueError("Blender executable not found. Please configure Blender executable in Applications settings.")
    import math
    file_mib = os.path.getsize(blend_path) / (1024 * 1024)
    initial_seconds = 3 + file_mib / 20
    if isinstance(est_seconds, (int, float)) and math.isfinite(est_seconds) and est_seconds > 0:
        initial_seconds = est_seconds
    report_status(
        f"Blender: Opening {os.path.basename(blend_path)} ({file_mib:,.0f} MB) Â· "
        f"{_blender_extraction_estimate(initial_seconds)} for extraction"
    )
    with tempfile.NamedTemporaryFile(suffix='.usdc', delete=False) as tmp:
        temp_usd_path = tmp.name
    py_script = _procedural_mtlx().BLENDER_PROCEDURAL_EXTRACTOR + "\n" + _BLENDER_MATERIALX_EXTRACTOR + r"""
import array, bpy, json, sys, os
line = sys.stdin.readline()
if not line:
    sys.exit(1)
config = json.loads(line)
usd_path = config['usdPath']
selected = config.get('selectedObjects')
material_mode = config.get('materialMode', 'off')
export_skeletons = bool(config.get('exportSkeletons', False))
usd_properties = bpy.ops.wm.usd_export.get_rna_type().properties
collection_instances = config.get('collectionInstances', False) and 'use_instancing' in usd_properties

EXPORTABLE_TYPES = {'MESH', 'CURVE', 'CURVES', 'SURFACE', 'META', 'FONT', 'VOLUME', 'HAIR', 'POINTCLOUD', 'GPENCIL', 'GREASEPENCIL'}
def is_exportable(obj):
    if obj.type == 'CURVE':
        data = getattr(obj, 'data', None)
        has_geo = bool(
            data is not None and (
                getattr(data, 'bevel_depth', 0.0) > 0.0
                or getattr(data, 'extrude', 0.0) > 0.0
                or getattr(data, 'bevel_object', None) is not None
            )
        )
        has_mesh_mod = any(
            getattr(m, 'type', None) in {'SCREW', 'SKIN', 'SOLIDIFY', 'REMESH'}
            for m in getattr(obj, 'modifiers', ())
        )
        return has_geo or has_mesh_mod
    if obj.type in EXPORTABLE_TYPES:
        return True
    if obj.type == 'EMPTY' and getattr(obj, 'instance_type', None) == 'COLLECTION' and getattr(obj, 'instance_collection', None) is not None:
        return True
    return False

scene_name = config.get('sceneName')
scenes = list(bpy.data.scenes)
win_scene = bpy.context.window.scene if bpy.context.window and bpy.context.window.scene else bpy.context.scene
if scene_name:
    best = bpy.data.scenes.get(scene_name)
    if best is None:
        raise RuntimeError(f'Blender scene {scene_name!r} no longer exists; rescan and select a scene')
    bpy.context.window.scene = best
elif isinstance(selected, list) and len(selected) > 0:
    sel_set = set(selected)
    best = max(scenes, key=lambda s: (sum(1 for o in s.objects if o.name in sel_set), 1 if (win_scene and s.name == win_scene.name) else 0))
    if best is not None:
        bpy.context.window.scene = best
elif win_scene is None or not any(is_exportable(o) for o in win_scene.objects):
    best = max(scenes, key=lambda s: sum(1 for o in s.objects if is_exportable(o)), default=None)
    if best is not None:
        bpy.context.window.scene = best

target_scene = bpy.context.window.scene
print('\nORCHFLOW_BLENDER_PHASE:Evaluating scene ' + target_scene.name + '...', flush=True)

def _get_col_vis(scene):
    vis_map = {}
    def walk(lc, parent_vis, is_root=False):
        vis = True if is_root else (parent_vis and not getattr(lc, 'exclude', False) and not getattr(lc, 'hide_viewport', False) and not getattr(lc.collection, 'hide_viewport', False) and not getattr(lc.collection, 'hide_render', False))
        cname = lc.collection.name
        vis_map[cname] = vis_map.get(cname, False) or bool(vis)
        for child in lc.children:
            walk(child, vis, False)
    if scene.view_layers:
        walk(scene.view_layers[0].layer_collection, True, True)
    return vis_map

col_vis = _get_col_vis(target_scene)
vl = target_scene.view_layers[0] if target_scene.view_layers else None
default_visible = []
for obj in target_scene.objects:
    if not is_exportable(obj):
        continue
    is_hidden_vl = False
    if vl is not None:
        try:
            is_hidden_vl = bool(obj.hide_get(view_layer=vl))
        except Exception:
            is_hidden_vl = False
    cols = [c.name for c in obj.users_collection if c.name in col_vis] or [c.name for c in obj.users_collection]
    if (
        any(col_vis.get(c, True) for c in cols)
        and not getattr(obj, 'hide_viewport', False)
        and not getattr(obj, 'hide_render', False)
        and not is_hidden_vl
    ):
        default_visible.append(obj.name)

def _enable_collections(lc):
    lc.exclude = False
    lc.hide_viewport = False
    for child in lc.children:
        _enable_collections(child)
_enable_collections(bpy.context.view_layer.layer_collection)

for img in bpy.data.images:
    fp = getattr(img, 'filepath', '') or ''
    if fp:
        try:
            lib = getattr(img, 'library', None)
            abs_fp = os.path.abspath(bpy.path.abspath(fp, library=lib))
            if abs_fp != fp:
                img.filepath = abs_fp
        except Exception:
            pass

def _unhide_collection_tree(col, visited=None):
    if visited is None:
        visited = set()
    if col is None:
        return
    cid = (col.name, getattr(getattr(col, 'library', None), 'filepath', '') or '')
    if cid in visited:
        return
    visited.add(cid)
    for attr in ('hide_viewport', 'hide_render'):
        try:
            if getattr(col, attr, False):
                setattr(col, attr, False)
        except Exception:
            pass
    for o in getattr(col, 'all_objects', ()):
        for attr in ('hide_viewport', 'hide_render'):
            try:
                if getattr(o, attr, False):
                    setattr(o, attr, False)
            except Exception:
                pass
        if o.type == 'EMPTY' and getattr(o, 'instance_type', None) == 'COLLECTION' and getattr(o, 'instance_collection', None) is not None:
            _unhide_collection_tree(o.instance_collection, visited)

for obj in bpy.context.view_layer.objects:
    for attr in ('hide_viewport', 'hide_render'):
        try:
            if getattr(obj, attr, False):
                setattr(obj, attr, False)
        except Exception:
            pass
    try:
        if obj.hide_get():
            obj.hide_set(False)
    except Exception:
        pass
    if obj.type == 'EMPTY' and getattr(obj, 'instance_type', None) == 'COLLECTION' and getattr(obj, 'instance_collection', None) is not None:
        _unhide_collection_tree(obj.instance_collection)

for obj in bpy.data.objects:
    try:
        obj["orchflow_blender_object"] = obj.name
    except Exception:
        pass

# Realize collection instances and apply topology-generating modifiers (e.g. Mirror/Array/Solidify)
# on instanced/modifier-driven meshes so Blender's USD exporter does not fall back to
# the un-evaluated base mesh datablock, while preserving Armature modifiers when export_skeletons=True.
inst_empties = [
    o for o in list(bpy.context.view_layer.objects)
    if o.type == 'EMPTY'
    and getattr(o, 'instance_type', None) == 'COLLECTION'
    and getattr(o, 'instance_collection', None) is not None
]
if inst_empties:
    if bpy.context.mode != 'OBJECT':
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass
    for ie in inst_empties:
        try:
            bpy.ops.object.select_all(action='DESELECT')
            ie.select_set(True)
            bpy.context.view_layer.objects.active = ie
            bpy.ops.object.duplicates_make_real(use_base_parent=True, use_hierarchy=True)
            ie.instance_type = 'NONE'
        except Exception:
            pass
try:
    bpy.context.view_layer.update()
    TOPO_MODS = {'MIRROR', 'ARRAY', 'SOLIDIFY'}
    for obj in list(bpy.context.view_layer.objects):
        if obj.type != 'MESH' or not obj.modifiers:
            continue
        topo_names = [m.name for m in obj.modifiers if m.type in TOPO_MODS and m.show_viewport]
        if not topo_names:
            continue
        if obj.data and obj.data.users > 1:
            obj.data = obj.data.copy()
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        for mname in topo_names:
            try:
                bpy.ops.object.modifier_apply(modifier=mname)
            except Exception:
                pass
except Exception:
    pass

linked_mat_names = {m.name for m in bpy.data.materials if getattr(m, 'library', None) is not None}
used_mat_names = {m.name for m in bpy.data.materials}
for m in bpy.data.materials:
    if getattr(m, 'library', None) is None and m.name in linked_mat_names:
        cand = f"{m.name}__local"
        idx = 1
        while cand in used_mat_names:
            cand = f"{m.name}__local_{idx}"
            idx += 1
        m.name = cand
        used_mat_names.add(cand)

export_targets = set(str(x) for x in selected) if isinstance(selected, list) and len(selected) > 0 else set(default_visible)
estimate_objects = {obj for obj in target_scene.objects
                    if is_exportable(obj) and (not export_targets or obj.name in export_targets)}
if export_targets:
    for obj in target_scene.objects:
        if obj.type == 'EMPTY' and obj.name in export_targets:
            estimate_objects.update(child for child in obj.children_recursive if is_exportable(child))
for obj in tuple(estimate_objects):
    collection = getattr(obj, 'instance_collection', None)
    if collection is not None:
        estimate_objects.update(child for child in collection.all_objects if is_exportable(child))
print('\nORCHFLOW_BLENDER_SCENE_SIZE:' + json.dumps({
    'objects': len(estimate_objects),
    'faces': sum(len(obj.data.polygons) for obj in estimate_objects if obj.type == 'MESH'),
    'modifiers': sum(len(obj.modifiers) for obj in estimate_objects),
    'frames': max(1, target_scene.frame_end - target_scene.frame_start + 1) if export_skeletons else 1,
    'materials': material_mode != 'off',
}), flush=True)
selected_only = False
exported_names = set()
if export_targets:
    bpy.context.view_layer.update()
    to_select = set()
    for obj in target_scene.objects:
        if obj.name in export_targets:
            curr = obj
            while curr is not None:
                to_select.add(curr)
                curr = curr.parent
            if obj.type == 'EMPTY':
                for child in getattr(obj, 'children_recursive', ()):
                    to_select.add(child)
            for m in getattr(obj, 'modifiers', ()):
                if getattr(m, 'type', None) == 'ARMATURE' and getattr(m, 'object', None) is not None:
                    arm = m.object
                    while arm is not None:
                        to_select.add(arm)
                        arm = arm.parent
                elif getattr(m, 'type', None) == 'PARTICLE_SYSTEM':
                    ps = getattr(m, 'particle_system', None)
                    pset = getattr(ps, 'settings', None) if ps is not None else None
                    if pset is not None:
                        io = getattr(pset, 'instance_object', None)
                        ic = getattr(pset, 'instance_collection', None)
                        if io is not None:
                            for attr in ('hide_viewport', 'hide_render'):
                                try: setattr(io, attr, False)
                                except Exception: pass
                        if ic is not None:
                            _unhide_collection_tree(ic)
                elif getattr(m, 'type', None) == 'NODES':
                    try:
                        for k in m.keys():
                            val = m[k]
                            if isinstance(val, bpy.types.Collection):
                                _unhide_collection_tree(val)
                            elif isinstance(val, bpy.types.Object):
                                for attr in ('hide_viewport', 'hide_render'):
                                    try: setattr(val, attr, False)
                                    except Exception: pass
                    except Exception:
                        pass
    # Capture the evaluated placements before linking temporary objects into the scene.
    # Ordinary objects sharing a mesh datablock still export as separate USD meshes.
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    materialized_parents = set()
    proto_data_cache = {}
    placements = []
    mesh_placement_counts = {}
    for inst in depsgraph.object_instances:
        if not getattr(inst, 'is_instance', False):
            continue
        parent_ev = getattr(inst, 'parent', None)
        if parent_ev is None:
            continue
        parent_orig = getattr(parent_ev, 'original', parent_ev)
        if parent_orig not in to_select or parent_orig.type == 'EMPTY':
            continue
        inst_obj = getattr(inst, 'object', None)
        if inst_obj is None or inst_obj.type not in EXPORTABLE_TYPES:
            continue
        eval_data = getattr(inst_obj, 'data', None)
        if eval_data is None:
            continue
        if inst_obj.type == 'MESH' and len(eval_data.polygons) == 0:
            continue
        data_key = (inst_obj.type, eval_data.as_pointer())
        group_key = (parent_orig, data_key)
        placements.append((group_key, eval_data, inst.matrix_world.copy()))
        if collection_instances and inst_obj.type == 'MESH':
            mesh_placement_counts[group_key] = mesh_placement_counts.get(group_key, 0) + 1

    prototype_collections = {}
    instance_folder = None
    inst_counter = 0
    for group_key, eval_data, transform in placements:
        parent_orig, data_key = group_key
        proto_data = proto_data_cache.get(data_key)
        if proto_data is None:
            if data_key[0] == 'MESH':
                try:
                    cand = eval_data.copy()
                    if len(cand.vertices) > 0 and len(cand.polygons) > 0:
                        proto_data = cand
                    else:
                        bpy.data.meshes.remove(cand)
                except Exception:
                    proto_data = None
                if proto_data is None:
                    try:
                        import bmesh
                        bm = bmesh.new()
                        bm.from_mesh(eval_data)
                        proto_data = bpy.data.meshes.new(f"OrchFlowInstProto_{len(proto_data_cache)}")
                        bm.to_mesh(proto_data)
                        bm.free()
                        for mat in getattr(eval_data, 'materials', ()):
                            proto_data.materials.append(mat)
                        if len(proto_data.vertices) == 0 or len(proto_data.polygons) == 0:
                            bpy.data.meshes.remove(proto_data)
                            proto_data = None
                    except Exception:
                        proto_data = None
                if proto_data is None:
                    continue
            else:
                try:
                    proto_data = eval_data.copy()
                except Exception:
                    continue
            proto_data_cache[data_key] = proto_data
        inst_counter += 1
        placement_name = f"{parent_orig.name}__inst_{inst_counter}"
        if mesh_placement_counts.get(group_key, 0) > 1:
            collection = prototype_collections.get(group_key)
            if collection is None:
                collection = bpy.data.collections.new(f"{parent_orig.name} USD prototype")
                prototype = bpy.data.objects.new(f"{parent_orig.name} USD mesh", proto_data)
                collection.objects.link(prototype)
                prototype_collections[group_key] = collection
            dup = bpy.data.objects.new(placement_name, None)
            dup.instance_type = 'COLLECTION'
            dup.instance_collection = collection
        else:
            dup = bpy.data.objects.new(placement_name, proto_data)
        if instance_folder is None:
            instance_folder = bpy.data.objects.new("Instances", None)
            target_scene.collection.objects.link(instance_folder)
            to_select.add(instance_folder)
        target_scene.collection.objects.link(dup)
        dup.parent = instance_folder
        dup.matrix_world = transform
        try:
            dup["orchflow_blender_object"] = parent_orig.name
        except Exception:
            pass
        to_select.add(dup)
        materialized_parents.add(parent_orig)
    for p_orig in materialized_parents:
        try:
            if getattr(p_orig, 'instance_type', 'NONE') in ('VERTS', 'FACES'):
                p_orig.instance_type = 'NONE'
        except Exception:
            pass
        has_gn = any(getattr(m, 'type', None) == 'NODES' for m in getattr(p_orig, 'modifiers', ()))
        hide_emitter = (
            has_gn
            or not getattr(p_orig, 'show_instancer_for_viewport', True)
            or not getattr(p_orig, 'show_instancer_for_render', True)
            or (p_orig.type == 'MESH' and getattr(p_orig, 'data', None) is not None and len(p_orig.data.polygons) == 0)
        )
        if hide_emitter and p_orig in to_select:
            to_select.discard(p_orig)
    if materialized_parents:
        bpy.context.view_layer.update()
    for obj in bpy.context.view_layer.objects:
        try:
            obj.select_set(obj in to_select)
            if obj in to_select:
                exported_names.add(obj.name)
        except Exception:
            pass
    if exported_names:
        selected_only = True
if not exported_names:
    exported_names = {o.name for o in target_scene.objects if is_exportable(o)}

props = usd_properties
kwargs = {
    'filepath': usd_path,
    'root_prim_path': '/root',
    'export_meshes': True,
    'export_materials': True,
    'export_lights': False,
    'export_cameras': False,
    'export_curves': True,
    'export_volumes': False,
    'export_hair': True,
    'export_points': True,
    'export_armatures': export_skeletons,
    'export_shapekeys': export_skeletons,
    'export_animation': export_skeletons,
    'only_deform_bones': True,
    'export_normals': True,
    'export_uvmaps': True,
    'export_mesh_colors': True,
    'generate_preview_surface': True,
    'export_textures_mode': 'KEEP',
    'relative_paths': False,
    'convert_world_material': False,
    'use_instancing': True,
    'evaluation_mode': 'VIEWPORT',
    'export_subdivision': 'BEST_MATCH',
    'export_custom_properties': True,
    'author_blender_name': True,
    'selected_objects_only': selected_only,
}
if 'convert_orientation' in props:
    kwargs['convert_orientation'] = True

for k in list(kwargs.keys()):
    if k not in props:
        del kwargs[k]

# A single-frame scene is a posed snapshot. Animation export is required for
# UsdSkel, but must not replace its saved pose with another render-range frame.
export_scene = bpy.context.scene
if (kwargs.get('export_armatures') and kwargs.get('export_animation')
        and export_scene.frame_start == export_scene.frame_end):
    pose_frame = export_scene.frame_current
    export_scene.frame_start = pose_frame
    export_scene.frame_end = pose_frame

if kwargs.get('export_animation'):
    frames = max(1, export_scene.frame_end - export_scene.frame_start + 1)
    print(f'\nORCHFLOW_BLENDER_PHASE:Exporting geometry, hair and {frames} animation frame(s)...', flush=True)
else:
    print('\nORCHFLOW_BLENDER_PHASE:Exporting selected geometry and hair...', flush=True)
res = bpy.ops.wm.usd_export(**kwargs)
if 'FINISHED' not in res:
    raise RuntimeError(f'bpy.ops.wm.usd_export returned {res}')
mat_bundles = {}
if material_mode != 'off':
    print('\nORCHFLOW_BLENDER_PHASE:Reading material networks...', flush=True)
    mat_bundles = {
        'auto': _extract_blender_materials(target_scene, 'auto'),
        'octane': _extract_blender_materials(target_scene, 'octane'),
        'cycles': _extract_blender_materials(target_scene, 'cycles'),
    }
library_dirs = []
for lib in getattr(bpy.data, 'libraries', ()):
    lfp = getattr(lib, 'filepath', '') or ''
    if lfp:
        try:
            ldir = os.path.dirname(os.path.abspath(bpy.path.abspath(lfp)))
            if ldir and ldir not in library_dirs:
                library_dirs.append(ldir)
        except Exception:
            pass
meta = {
    'scene': target_scene.name,
    'sceneObjects': sorted(exported_names),
    'defaultVisible': default_visible,
    'libraryDirs': library_dirs,
}
print('\nORCHFLOW_BLENDER_META:' + json.dumps(meta), flush=True)
if mat_bundles:
    print('\nORCHFLOW_BLENDER_MATERIALS:' + json.dumps(mat_bundles), flush=True)
print('\nORCHFLOW_BLENDER_EXPORT:SUCCESS', flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
"""
    temp_py_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', encoding='utf-8', delete=False) as py_tmp:
            py_tmp.write(py_script)
            temp_py_path = py_tmp.name
        cmd = [blender_exe, "--background"]
        if material_mode == 'off':
            cmd.append("--factory-startup")
        cmd.extend([blend_path, "--python-exit-code", "1", "--python", temp_py_path])
        payload = json.dumps({
            "usdPath": temp_usd_path,
            "selectedObjects": extract_objects,
            "materialMode": material_mode,
            "exportSkeletons": export_skeletons,
            "sceneName": requested_scene,
            "collectionInstances": collection_instances,
        })
        try:
            returncode, stdout, stderr = _run_blender_extract_process(cmd, payload)
        finally:
            report_status("")
        if returncode != 0 or 'ORCHFLOW_BLENDER_EXPORT:SUCCESS' not in stdout:
            raise RuntimeError(f"Blender headless extraction failed: {stderr} {stdout}")
        if not os.path.isfile(temp_usd_path) or os.path.getsize(temp_usd_path) == 0:
            raise RuntimeError(f"Blender failed to produce USD data for {blend_path}")
        scene_name = ""
        scene_objects = set()
        default_visible = []
        library_dirs = []
        mat_bundles = {}
        for line in stdout.splitlines():
            if line.startswith("ORCHFLOW_BLENDER_META:"):
                try:
                    meta = json.loads(line[len("ORCHFLOW_BLENDER_META:"):].strip())
                    scene_name = str(meta.get("scene") or "")
                    scene_objects = set(meta.get("sceneObjects") or [])
                    default_visible = list(meta.get("defaultVisible") or [])
                    library_dirs = [str(d) for d in (meta.get("libraryDirs") or []) if d]
                except Exception:
                    pass
            elif line.startswith("ORCHFLOW_BLENDER_MATERIALS:"):
                try:
                    mat_bundles, _ = json.JSONDecoder().raw_decode(line[len("ORCHFLOW_BLENDER_MATERIALS:"):].lstrip())
                except Exception:
                    pass
        if requested_scene and scene_name != requested_scene:
            raise RuntimeError(f'Blender did not confirm export of requested scene {requested_scene!r}')
        temp_layer = Sdf.Layer.FindOrOpen(temp_usd_path)
        if not temp_layer:
            raise RuntimeError("Failed to read exported USD from Blender")
        report_status(f"Blender: Ingesting extracted scene layer into memory...")
        blend_dir = os.path.dirname(os.path.abspath(blend_path))
        search_dirs = [blend_dir] + [d for d in library_dirs if d != blend_dir]

        def _anchor_asset_path(p):
            if not p or os.path.isabs(p) or p.startswith('anon:'):
                return p
            for base_d in search_dirs:
                cand = os.path.abspath(os.path.join(base_d, p))
                if os.path.exists(cand) or (
                    UsdShade.UdimUtils.IsUdimIdentifier(cand)
                    and UsdShade.UdimUtils.ResolveUdimTilePaths(cand, temp_layer)
                ):
                    return cand
            return p

        UsdUtils.ModifyAssetPaths(temp_layer, _anchor_asset_path)
        if prev_entry is not None and extract_objects != selected_objects:
            raw_layer = Sdf.Layer.CreateAnonymous('blender_full.usdc')
            raw_layer.TransferContent(prev_entry["raw_layer"])

            def _merge_prim_tree(src_spec, dst_path):
                dst_spec = raw_layer.GetPrimAtPath(dst_path)
                if not dst_spec:
                    Sdf.CreatePrimInLayer(raw_layer, dst_path)
                    Sdf.CopySpec(temp_layer, src_spec.path, raw_layer, dst_path)
                    return
                for child_name, child_spec in src_spec.nameChildren.items():
                    _merge_prim_tree(child_spec, dst_path.AppendChild(child_name))

            src_root = temp_layer.GetPrimAtPath('/root')
            if src_root:
                _merge_prim_tree(src_root, Sdf.Path('/root'))
            scene_objects = set(prev_entry["scene_objects"]) | scene_objects
            merged_bundles = {}
            for mode_k in set(prev_entry.get("mat_bundles", {}).keys()) | set(mat_bundles.keys()):
                merged_bundles[mode_k] = {
                    **(prev_entry.get("mat_bundles") or {}).get(mode_k, {}),
                    **mat_bundles.get(mode_k, {}),
                }
            mat_bundles = merged_bundles
        else:
            raw_layer = Sdf.Layer.CreateAnonymous('blender_full.usdc')
            raw_layer.TransferContent(temp_layer)
        del temp_layer
        has_materials = bool(mat_bundles)
        try:
            should_write_disk = True
            if os.path.isfile(disk_json) and os.path.isfile(disk_usdc):
                try:
                    with open(disk_json, 'r', encoding='utf-8') as f:
                        prev_cached = json.load(f)
                    prev_objs = set(prev_cached.get('sceneObjects') or [])
                    prev_has_mats = bool(prev_cached.get('hasMaterials'))
                    if scene_objects.issubset(prev_objs) and len(prev_objs) > len(scene_objects) and (not has_materials or prev_has_mats):
                        should_write_disk = False
                except Exception:
                    pass
            if should_write_disk:
                os.makedirs(cache_dir, exist_ok=True)
                tmp_u = f"{disk_usdc[:-5]}.tmp.{os.getpid()}.usdc"
                tmp_j = f"{disk_json[:-5]}.tmp.{os.getpid()}.json"
                raw_layer.Export(tmp_u)
                with open(tmp_j, 'w', encoding='utf-8') as f:
                    json.dump({
                        'scene': scene_name,
                        'sceneObjects': sorted(scene_objects),
                        'defaultVisible': default_visible,
                        'hasMaterials': has_materials,
                        'matBundles': mat_bundles,
                    }, f)
                os.replace(tmp_u, disk_usdc)
                os.replace(tmp_j, disk_json)
                _remove_blender_mtlx_disk_caches(disk_usdc)
                _prune_disk_caches(keep_paths=(disk_usdc, disk_json))
        except Exception:
            pass
        raw_entry = {
            "raw_layer": raw_layer,
            "mat_bundles": mat_bundles,
            "has_materials": has_materials,
            "scene": scene_name,
            "scene_objects": scene_objects,
            "default_visible": default_visible,
        }
        full_key = (norm_path, mtime, scene_name, *cache_settings)
        while len(_BLENDER_FULL_LAYER_CACHE) >= _MAX_BLENDER_FULL_CACHE:
            _BLENDER_FULL_LAYER_CACHE.pop(next(iter(_BLENDER_FULL_LAYER_CACHE)))
        _BLENDER_FULL_LAYER_CACHE[full_key] = raw_entry
        return _materialize_mode(raw_entry)
    finally:
        for tmp_path in (temp_usd_path, temp_py_path):
            if tmp_path and os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass


def _filter_blender_stage_in_memory(stage, sel_set):
    import re
    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdSkel, UsdVol

    sanitized_sel = {re.sub(r'[^A-Za-z0-9_]', '_', str(s)) for s in sel_set}

    def _name_selected(name):
        return name in sel_set or name in sanitized_sel

    def _get_blender_obj_name(prim):
        for attr_name in ('userProperties:orchflow_blender_object', 'blenderName:object', 'userProperties:blender:object_name'):
            attr = prim.GetAttribute(attr_name)
            if attr and attr.HasAuthoredValue():
                val = attr.Get()
                if isinstance(val, str) and val:
                    return val
        return None

    def _is_under_prototypes(path):
        parts = str(path).split('/')
        return 'prototypes' in parts

    def _is_prim_selected(prim):
        curr = prim
        ancestor_names = []
        ancestors = []
        while curr and curr.GetPath() != Sdf.Path.absoluteRootPath:
            ancestors.append(curr)
            name = _get_blender_obj_name(curr)
            if name:
                ancestor_names.append(name)
            curr = curr.GetParent()
        if ancestor_names:
            return any(_name_selected(name) for name in ancestor_names)
        return any(_name_selected(a.GetName()) for a in ancestors)

    def _collect_referenced_proto_paths(prim, out_paths, visited=None):
        if visited is None:
            visited = set()
        p_path = prim.GetPath()
        if p_path in visited:
            return
        visited.add(p_path)
        for spec in prim.GetPrimStack():
            if not spec.hasReferences:
                continue
            for ref in spec.referenceList.GetAddedOrExplicitItems():
                if not ref.assetPath and ref.primPath and not ref.primPath.isEmpty:
                    target = stage.GetPrimAtPath(ref.primPath)
                    out_paths.add(ref.primPath)
                    if target and target.IsValid():
                        for desc in Usd.PrimRange(target):
                            _collect_referenced_proto_paths(desc, out_paths, visited)
        if prim.IsInstance():
            proto = prim.GetPrototype()
            if proto and proto.IsValid():
                for desc in Usd.PrimRange(proto):
                    if desc.IsInstance():
                        _collect_referenced_proto_paths(desc, out_paths, visited)

    KEEP_CURVE_PRIMVARS = {
        'primvars:displayColor',
        'primvars:displayOpacity',
        'primvars:st',
        'primvars:uv',
        'primvars:normals',
        'primvars:widths',
    }
    to_remove = []
    to_hide = []
    to_clean_curves = []
    referenced_proto_paths = set()
    kept_instance_paths = set()

    for prim in stage.Traverse():
        if _is_under_prototypes(prim.GetPath()):
            continue
        if prim.IsA(UsdGeom.Subset):
            continue
        if prim.IsInstance():
            if _is_prim_selected(prim):
                kept_instance_paths.add(prim.GetPath())
                _collect_referenced_proto_paths(prim, referenced_proto_paths)
            else:
                to_hide.append(prim.GetPath())
            continue
        if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdVol.Volume):
            keep = _is_prim_selected(prim)
            if prim.IsA(UsdGeom.BasisCurves):
                bc = UsdGeom.BasisCurves(prim)
                pts = bc.GetPointsAttr().Get()
                widths = bc.GetWidthsAttr().Get()
                if not pts or len(pts) == 0:
                    to_remove.append(prim.GetPath())
                    continue
                elif widths and min(widths) >= 1.0:
                    to_remove.append(prim.GetPath())
                    continue
                elif keep:
                    to_clean_curves.append(prim)
            elif prim.IsA(UsdVol.Volume):
                has_valid_field = any(
                    r.GetName().startswith('field:')
                    and any(stage.GetPrimAtPath(t).IsValid() for t in r.GetTargets())
                    for r in prim.GetAuthoredRelationships()
                )
                if not has_valid_field and not prim.GetChildren():
                    to_remove.append(prim.GetPath())
                    continue
            if not keep:
                to_hide.append(prim.GetPath())
        elif prim.GetTypeName() in ('SphereLight', 'DistantLight', 'RectLight', 'DiskLight', 'CylinderLight', 'DomeLight', 'Camera'):
            to_remove.append(prim.GetPath())

    for prim in to_clean_curves:
        for prop_name in prim.GetPropertyNames():
            if prop_name.startswith('primvars:') and prop_name not in KEEP_CURVE_PRIMVARS:
                prim.RemoveProperty(prop_name)

    for path in to_hide:
        p = stage.GetPrimAtPath(path)
        if not p or not p.IsValid():
            continue
        has_non_subset_child = (not p.IsInstance()) and any(
            not child.IsA(UsdGeom.Subset) for child in p.GetChildren()
        )
        if not has_non_subset_child:
            # Deactivate unselected leaf geometry/instances so they are excluded from
            # flattening, RTX snapshots, and ovstage population.
            p.SetActive(False)
        elif p.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(p).MakeInvisible()

    has_sublayer_overlay = bool(stage.GetRootLayer().subLayerPaths)
    for path in to_remove:
        p = stage.GetPrimAtPath(path)
        if p and p.IsValid():
            if has_sublayer_overlay:
                p.SetActive(False)
            else:
                stage.RemovePrim(path)

    if has_sublayer_overlay:
        return

    def _has_geom_descendant(prim):
        if prim.IsInstance() and prim.GetPath() in kept_instance_paths:
            return True
        if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdVol.Volume) or prim.IsA(UsdVol.FieldBase):
            return True
        return any(_has_geom_descendant(child) for child in prim.GetAllChildren())

    def _prune_empty_ancestors(prim):
        for child in list(prim.GetAllChildren()):
            if (
                child.GetName() in ('_materials', '_OrchFlowMaterials', 'prototypes')
                or child.IsInstance()
                or child.IsA(UsdShade.Material)
                or child.IsA(UsdShade.Shader)
                or child.IsA(UsdSkel.Skeleton)
                or child.IsA(UsdSkel.BlendShape)
                or child.IsA(UsdVol.FieldBase)
            ):
                continue
            _prune_empty_ancestors(child)
            if not _has_geom_descendant(child):
                stage.RemovePrim(child.GetPath())

    root_prim = stage.GetDefaultPrim() or stage.GetPrimAtPath('/root') or stage.GetPseudoRoot()
    _prune_empty_ancestors(root_prim)

    # Prune unused prototype definitions under /root/prototypes while keeping every referenced prototype intact
    protos_scope = root_prim.GetChild('prototypes') if root_prim != stage.GetPseudoRoot() else stage.GetPrimAtPath('/prototypes')
    if protos_scope:
        for proto_child in list(protos_scope.GetAllChildren()):
            pp = proto_child.GetPath()
            if not any(rp == pp or rp.HasPrefix(pp) or pp.HasPrefix(rp) for rp in referenced_proto_paths):
                stage.RemovePrim(pp)
        if not list(protos_scope.GetAllChildren()):
            stage.RemovePrim(protos_scope.GetPath())

    used_materials = set()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        for rel in prim.GetRelationships():
            if rel.GetName() == 'material:binding' or rel.GetName().startswith('material:binding:'):
                for target in rel.GetTargets():
                    used_materials.add(target.GetPrimPath())

    mats_scope = root_prim.GetChild('_materials') if root_prim != stage.GetPseudoRoot() else stage.GetPrimAtPath('/_materials')
    if mats_scope:
        for mat_prim in list(mats_scope.GetAllChildren()):
            if mat_prim.IsA(UsdShade.Material) and mat_prim.GetPath() not in used_materials:
                stage.RemovePrim(mat_prim.GetPath())


def _blender_stage_layer(source_layer, name):
    from pxr import Sdf

    layer = Sdf.Layer.CreateAnonymous(name)
    layer.subLayerPaths = [source_layer.identifier]
    # USD reads stage metrics from the root layer. A sublayer alone would
    # silently give a meter-authored Blender export centimeter units.
    for key in ('defaultPrim', 'metersPerUnit', 'upAxis', 'startTimeCode',
                'endTimeCode', 'timeCodesPerSecond', 'framesPerSecond'):
        if source_layer.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, source_layer.pseudoRoot.GetInfo(key))
    return layer


def get_or_extract_blender_memory_stage(blend_path, selections=None, reload=False, material_mode='off', est_seconds=None, convert_procedurals=False, export_skeletons=False, scene_name=None):
    import os
    from pxr import Sdf, Usd, UsdGeom
    material_mode = material_mode if material_mode in ('off', 'auto', 'octane', 'cycles') else 'off'
    convert_procedurals = bool(convert_procedurals)
    export_skeletons = bool(export_skeletons)
    if not os.path.isfile(blend_path):
        raise ValueError(f"Blender file does not exist: {blend_path}")
    mtime = os.path.getmtime(blend_path)
    norm_path = os.path.normcase(os.path.abspath(blend_path))
    sel_key = None if selections is None else tuple(sorted(str(x) for x in selections))
    cache_key = (norm_path, mtime, sel_key, material_mode, convert_procedurals, export_skeletons, scene_name)
    if not reload and cache_key in _BLENDER_STAGE_CACHE:
        stage = _BLENDER_STAGE_CACHE.pop(cache_key)
        _BLENDER_STAGE_CACHE[cache_key] = stage
        return stage

    if sel_key == ():
        mem_layer = Sdf.Layer.CreateAnonymous('blender_empty.usdc')
        stage = Usd.Stage.Open(mem_layer)
        root = UsdGeom.Xform.Define(stage, '/root')
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        while len(_BLENDER_STAGE_CACHE) >= _MAX_BLENDER_STAGE_CACHE:
            _BLENDER_STAGE_CACHE.pop(next(iter(_BLENDER_STAGE_CACHE)))
        _BLENDER_STAGE_CACHE[cache_key] = stage
        return stage

    entry = _get_or_extract_full_blender_layer(blend_path, mtime, selected_objects=selections, reload=reload, material_mode=material_mode, est_seconds=est_seconds, convert_procedurals=convert_procedurals, export_skeletons=export_skeletons, scene_name=scene_name)
    full_layer = entry["layer"]
    mem_layer = _blender_stage_layer(full_layer, 'blender_stage.usdc')
    stage = Usd.Stage.Open(mem_layer)
    if not stage:
        raise RuntimeError("Failed to open in-memory stage from Blender layer")
    if not stage.GetDefaultPrim():
        root_prim = stage.GetPrimAtPath('/root') or next(iter(stage.GetPseudoRoot().GetChildren()), None)
        if root_prim:
            stage.SetDefaultPrim(root_prim)
    filter_set = set(sel_key) if sel_key is not None else set(entry.get("default_visible") or [])
    if sel_key is not None or filter_set:
        report_status(f"Blender: Filtering {len(filter_set)} selected object(s)...")
        _filter_blender_stage_in_memory(stage, filter_set)
    # Keep full_layer alive alongside the cached stage.
    stage._orchflow_full_layer = full_layer
    while len(_BLENDER_STAGE_CACHE) >= _MAX_BLENDER_STAGE_CACHE:
        _BLENDER_STAGE_CACHE.pop(next(iter(_BLENDER_STAGE_CACHE)))
    _BLENDER_STAGE_CACHE[cache_key] = stage
    return stage


def _blender_gn_disk_cache_paths(norm_path, mtime, size, gn_object, params_json, input_hash, export_skeletons=False, scene_name=None, material_mode='off'):
    import hashlib
    cache_dir = _shared_cache_dir('blender')
    path_hash = hashlib.sha256(norm_path.encode('utf-8')).hexdigest()[:12]
    skel_tag = 'skel1' if export_skeletons else 'skel0'
    key_src = f"{norm_path}|{mtime}|{size}|v3-gn|{skel_tag}|{scene_name!r}|{gn_object}|{params_json}|{input_hash}|{material_mode}"
    key = hashlib.sha256(key_src.encode('utf-8')).hexdigest()[:24]
    return cache_dir, os.path.join(cache_dir, f"{path_hash}_gn_{key}.usdc"), os.path.join(cache_dir, f"{path_hash}_gn_{key}.json")


def get_or_process_blender_geometry_node_stage(
    blend_path,
    gn_object,
    gn_params=None,
    input_stage=None,
    reload=False,
    material_mode='off',
    est_seconds=None,
    convert_procedurals=False,
    export_skeletons=False,
    scene_name=None,
    input_sig=None,
):
    import hashlib, json, math, tempfile
    from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils

    gn_object = str(gn_object or '').strip()
    if not gn_object:
        raise ValueError("Geometry Nodes processing requires a target object name")
    if not os.path.isfile(blend_path):
        raise ValueError(f"Blender file does not exist: {blend_path}")

    material_mode = material_mode if material_mode in ('off', 'auto', 'octane', 'cycles') else 'off'
    convert_procedurals = bool(convert_procedurals)
    export_skeletons = bool(export_skeletons)
    norm_path = os.path.normcase(os.path.abspath(blend_path))
    mtime = os.path.getmtime(blend_path)
    file_size = os.path.getsize(blend_path)
    params_json = json.dumps(gn_params or {}, sort_keys=True)

    temp_input_usd = None
    input_hash = "none"
    try:
        def _export_temp_input_usd():
            nonlocal temp_input_usd
            if temp_input_usd is not None or input_stage is None:
                return temp_input_usd
            with tempfile.NamedTemporaryFile(suffix='.usdc', delete=False) as tmp_in:
                temp_input_usd = tmp_in.name
            flat_in = input_stage.Flatten()
            if not flat_in or not flat_in.Export(temp_input_usd):
                raise RuntimeError("Failed to serialize upstream stage for Blender Geometry Nodes input")
            return temp_input_usd

        if input_stage is not None:
            if input_sig:
                input_hash = f"sig_{str(input_sig)[:28]}"
            else:
                _export_temp_input_usd()
                h = hashlib.sha256()
                with open(temp_input_usd, 'rb') as f:
                    while True:
                        chunk = f.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                input_hash = h.hexdigest()[:32]

        mem_cache_key = (
            norm_path,
            mtime,
            file_size,
            gn_object,
            params_json,
            input_hash,
            material_mode,
            convert_procedurals,
            export_skeletons,
            scene_name,
        )
        if not reload and mem_cache_key in _BLENDER_GN_STAGE_CACHE:
            stage = _BLENDER_GN_STAGE_CACHE.pop(mem_cache_key)
            _BLENDER_GN_STAGE_CACHE[mem_cache_key] = stage
            return stage

        cache_dir, disk_usdc, disk_json = _blender_gn_disk_cache_paths(
            norm_path,
            mtime,
            file_size,
            gn_object,
            params_json,
            input_hash,
            export_skeletons=export_skeletons,
            scene_name=scene_name,
            material_mode=material_mode,
        )

        if reload:
            _evict_blender_caches(norm_path)
            _remove_blender_mtlx_disk_caches(disk_usdc)
            for p in (disk_usdc, disk_json):
                if os.path.isfile(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
        else:
            for k in [k for k in _BLENDER_GN_STAGE_CACHE if k[0] == norm_path and k[1] != mtime]:
                del _BLENDER_GN_STAGE_CACHE[k]

        def _wrap_gn_layer(raw_layer, mat_bundles):
            if material_mode != 'off' and mat_bundles.get(material_mode):
                mtlx_disk_path = _blender_mtlx_disk_cache_path(disk_usdc, material_mode, convert_procedurals)
                active_layer = None
                if not reload and os.path.isfile(mtlx_disk_path):
                    try:
                        cached_mtlx = Sdf.Layer.FindOrOpen(mtlx_disk_path)
                        if cached_mtlx:
                            _touch_cache_file(mtlx_disk_path)
                            active_layer = cached_mtlx
                    except Exception:
                        try:
                            os.remove(mtlx_disk_path)
                        except OSError:
                            pass
                if active_layer is None:
                    active_layer = Sdf.Layer.CreateAnonymous('blender_gn_mtlx.usdc')
                    active_layer.TransferContent(raw_layer)
                    _apply_blender_materialx_to_layer(
                        active_layer,
                        mat_bundles.get(material_mode) or {},
                        convert_procedurals=convert_procedurals,
                    )
                    tmp_m = f"{mtlx_disk_path[:-5]}.tmp.{os.getpid()}.usdc"
                    try:
                        os.makedirs(cache_dir, exist_ok=True)
                        if active_layer.Export(tmp_m):
                            os.replace(tmp_m, mtlx_disk_path)
                            _prune_disk_caches(keep_paths=(disk_usdc, disk_json, mtlx_disk_path))
                    except Exception:
                        pass
                    finally:
                        if os.path.exists(tmp_m):
                            try:
                                os.remove(tmp_m)
                            except OSError:
                                pass
            else:
                active_layer = raw_layer
            mem_layer = _blender_stage_layer(active_layer, 'blender_gn_stage.usdc')
            stage = Usd.Stage.Open(mem_layer)
            if not stage:
                raise RuntimeError("Failed to open in-memory stage from Blender Geometry Nodes layer")
            if not stage.GetDefaultPrim():
                root_prim = stage.GetPrimAtPath('/root') or next(iter(stage.GetPseudoRoot().GetChildren()), None)
                if root_prim:
                    stage.SetDefaultPrim(root_prim)
            stage._orchflow_full_layer = active_layer
            return stage

        if not reload and os.path.isfile(disk_usdc) and os.path.isfile(disk_json):
            try:
                with open(disk_json, 'r', encoding='utf-8') as f:
                    cached = json.load(f)
                has_mats = bool(cached.get("hasMaterials"))
                if (not scene_name or cached.get("scene") == scene_name) and (material_mode == 'off' or has_mats):
                    disk_layer = Sdf.Layer.FindOrOpen(disk_usdc)
                    if disk_layer:
                        _touch_cache_file(disk_usdc)
                        _touch_cache_file(disk_json)
                        report_status(f"Blender: Loading cached Geometry Nodes result for {gn_object}...")
                        stage = _wrap_gn_layer(disk_layer, cached.get("matBundles") or {})
                        while len(_BLENDER_GN_STAGE_CACHE) >= _MAX_BLENDER_GN_STAGE_CACHE:
                            _BLENDER_GN_STAGE_CACHE.pop(next(iter(_BLENDER_GN_STAGE_CACHE)))
                        _BLENDER_GN_STAGE_CACHE[mem_cache_key] = stage
                        return stage
            except Exception:
                pass

        if input_stage is not None:
            _export_temp_input_usd()

        blender_exe = find_blender_executable()
        if not blender_exe:
            raise ValueError("Blender executable not found. Please configure Blender executable in Applications settings.")
        file_mib = file_size / (1024 * 1024)
        initial_seconds = 3 + file_mib / 20
        if isinstance(est_seconds, (int, float)) and math.isfinite(est_seconds) and est_seconds > 0:
            initial_seconds = est_seconds
        report_status(
            f"Blender: Running Geometry Nodes on {gn_object} ({os.path.basename(blend_path)}) Â· "
            f"{_blender_extraction_estimate(initial_seconds)}"
        )

        with tempfile.NamedTemporaryFile(suffix='.usdc', delete=False) as tmp_out:
            temp_out_usd = tmp_out.name

        py_script = _procedural_mtlx().BLENDER_PROCEDURAL_EXTRACTOR + "\n" + _BLENDER_MATERIALX_EXTRACTOR + r"""
import array, bpy, json, sys, os
from mathutils import Matrix

line = sys.stdin.readline()
if not line:
    sys.exit(1)
config = json.loads(line)
usd_path = config['usdPath']
input_usd_path = config.get('inputUsdPath')
gn_object_name = config['gnObject']
gn_params = config.get('gnParams') or {}
material_mode = config.get('materialMode', 'off')
export_skeletons = bool(config.get('exportSkeletons', False))
scene_name = config.get('sceneName')

EXPORTABLE_TYPES = {'MESH', 'CURVE', 'CURVES', 'SURFACE', 'META', 'FONT', 'VOLUME', 'HAIR', 'POINTCLOUD', 'GPENCIL', 'GREASEPENCIL'}

def _has_gn(obj):
    return any(getattr(m, 'type', None) == 'NODES' and getattr(m, 'node_group', None) is not None for m in getattr(obj, 'modifiers', ()))

target_scene = None
if scene_name:
    target_scene = bpy.data.scenes.get(scene_name)
    if target_scene is None:
        raise RuntimeError(f'Blender scene {scene_name!r} no longer exists; rescan and select a scene')
else:
    for s in bpy.data.scenes:
        cand = s.objects.get(gn_object_name)
        if cand is not None and _has_gn(cand):
            target_scene = s
            break
    if target_scene is None:
        target_scene = bpy.context.window.scene if bpy.context.window and bpy.context.window.scene else bpy.context.scene

if bpy.context.window:
    bpy.context.window.scene = target_scene

gn_obj = target_scene.objects.get(gn_object_name)
if gn_obj is None:
    gn_obj = bpy.data.objects.get(gn_object_name)
    if gn_obj is not None:
        target_scene.collection.objects.link(gn_obj)
if gn_obj is None:
    raise RuntimeError(f'Geometry Nodes object {gn_object_name!r} no longer exists in {target_scene.name!r}')
if not _has_gn(gn_obj):
    raise RuntimeError(f'Object {gn_object_name!r} has no Geometry Nodes modifier with a node group')

def _enable_collections(lc):
    lc.exclude = False
    lc.hide_viewport = False
    for child in lc.children:
        _enable_collections(child)
_enable_collections(bpy.context.view_layer.layer_collection)

def _unhide_collection_tree(col, visited=None):
    if visited is None:
        visited = set()
    if col is None:
        return
    cid = (col.name, getattr(getattr(col, 'library', None), 'filepath', '') or '')
    if cid in visited:
        return
    visited.add(cid)
    for attr in ('hide_viewport', 'hide_render'):
        try:
            if getattr(col, attr, False):
                setattr(col, attr, False)
        except Exception:
            pass
    for o in getattr(col, 'all_objects', ()):
        for attr in ('hide_viewport', 'hide_render'):
            try:
                if getattr(o, attr, False):
                    setattr(o, attr, False)
            except Exception:
                pass

def _unhide_obj(o):
    for attr in ('hide_viewport', 'hide_render'):
        try:
            if getattr(o, attr, False):
                setattr(o, attr, False)
        except Exception:
            pass
    try:
        if o.hide_get():
            o.hide_set(False)
    except Exception:
        pass

for img in bpy.data.images:
    fp = getattr(img, 'filepath', '') or ''
    if fp:
        try:
            lib = getattr(img, 'library', None)
            abs_fp = os.path.abspath(bpy.path.abspath(fp, library=lib))
            if abs_fp != fp:
                img.filepath = abs_fp
        except Exception:
            pass

imported_objs = []
imported_geo = []
input_col = None
bound_via_socket = False

if input_usd_path and os.path.isfile(input_usd_path):
    pre_obj_names = {o.name for o in bpy.data.objects}
    imp_props = bpy.ops.wm.usd_import.get_rna_type().properties
    imp_kwargs = {
        'filepath': input_usd_path,
        'import_meshes': True,
        'import_curves': True,
        'import_materials': True,
        'import_lights': False,
        'import_cameras': False,
        'read_mesh_uvs': True,
        'read_mesh_colors': True,
        'set_frame_range': False,
        'import_all_materials': True,
    }
    for k in list(imp_kwargs.keys()):
        if k not in imp_props:
            del imp_kwargs[k]
    imp_res = bpy.ops.wm.usd_import(**imp_kwargs)
    if 'FINISHED' not in imp_res:
        raise RuntimeError(f'bpy.ops.wm.usd_import returned {imp_res}')
    imported_objs = [o for o in bpy.data.objects if o.name not in pre_obj_names]
    imported_geo = [o for o in imported_objs if o.type in ('MESH', 'CURVE', 'CURVES', 'POINTCLOUD')]
    if imported_geo:
        input_col = bpy.data.collections.new('OrchFlow_GN_Input')
        target_scene.collection.children.link(input_col)
        for io in imported_geo:
            _unhide_obj(io)
            try:
                input_col.objects.link(io)
            except Exception:
                pass
    bpy.context.view_layer.update()

def _socket_map(ng):
    smap = {}
    iface = getattr(ng, 'interface', None)
    if iface is not None and hasattr(iface, 'items_tree'):
        raw_items = [it for it in iface.items_tree if getattr(it, 'item_type', None) == 'SOCKET' and getattr(it, 'in_out', None) == 'INPUT']
    else:
        raw_items = list(getattr(ng, 'inputs', ()))
    for it in raw_items:
        ident = getattr(it, 'identifier', None) or getattr(it, 'name', None)
        if not ident:
            continue
        raw_t = getattr(it, 'socket_type', '') or getattr(it, 'bl_socket_idname', '') or ''
        smap[str(ident)] = raw_t
    return smap

def _set_mod_array_or_tuple(mod, ident, seq):
    vals = [float(x) for x in seq]
    try:
        cur = mod[ident]
        if hasattr(cur, '__len__'):
            for idx in range(min(len(cur), len(vals))):
                cur[idx] = vals[idx]
            return
    except Exception:
        pass
    try:
        mod[ident] = array.array('f', vals)
    except Exception:
        mod[ident] = tuple(vals)

_merged_input_obj_cache = None

def _build_merged_world_mesh(obj_name=None):
    imported_meshes = [o for o in imported_geo if o.type == 'MESH' and getattr(o, 'data', None) is not None]
    if not imported_meshes:
        return None
    if bpy.context.mode != 'OBJECT':
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass
    join_dups = []
    for src_obj in imported_meshes:
        dup_mesh = src_obj.data.copy()
        mw = src_obj.matrix_world.copy()
        dup_mesh.transform(mw)
        if mw.determinant() < 0:
            try:
                dup_mesh.flip_normals()
            except Exception:
                pass
        dup = bpy.data.objects.new(f'OrchFlow_GN_Join_{len(join_dups)}', dup_mesh)
        dup.matrix_world = Matrix.Identity(4)
        target_scene.collection.objects.link(dup)
        join_dups.append(dup)
    join_dup_names = [d.name for d in join_dups]
    if len(join_dups) > 1:
        bpy.ops.object.select_all(action='DESELECT')
        for d in join_dups:
            d.select_set(True)
        bpy.context.view_layer.objects.active = join_dups[0]
        bpy.ops.object.join()
    joined_obj = bpy.data.objects.get(join_dup_names[0])
    merged_mesh = joined_obj.data if joined_obj is not None else None
    for dname in join_dup_names:
        d_obj = bpy.data.objects.get(dname)
        if d_obj is not None:
            bpy.data.objects.remove(d_obj, do_unlink=True)
    if merged_mesh is None:
        return None
    if obj_name is None:
        return merged_mesh
    merged_obj = bpy.data.objects.new(obj_name, merged_mesh)
    merged_obj.matrix_world = Matrix.Identity(4)
    target_scene.collection.objects.link(merged_obj)
    return merged_obj

def _get_or_build_merged_input_obj():
    global _merged_input_obj_cache
    if _merged_input_obj_cache is not None:
        return _merged_input_obj_cache
    if not imported_geo:
        return None
    imported_meshes = [o for o in imported_geo if o.type == 'MESH' and getattr(o, 'data', None) is not None]
    if len(imported_meshes) > 1:
        merged = _build_merged_world_mesh('OrchFlow_GN_InputMerged')
        if merged is not None:
            imported_objs.append(merged)
            _merged_input_obj_cache = merged
            return merged
    _merged_input_obj_cache = imported_geo[0]
    return _merged_input_obj_cache

modified_gn_mods = []
for m in getattr(gn_obj, 'modifiers', ()):
    if getattr(m, 'type', None) != 'NODES':
        continue
    ng = getattr(m, 'node_group', None)
    if ng is None:
        continue
    mod_overrides = gn_params.get(m.name)
    if not isinstance(mod_overrides, dict):
        continue
    smap = _socket_map(ng)
    applied_any = False
    for ident, raw_val in mod_overrides.items():
        if ident not in smap:
            continue
        raw_t = smap[ident]
        try:
            use_attr_key = f"{ident}_use_attribute"
            try:
                if m[use_attr_key]:
                    m[use_attr_key] = 0
            except Exception:
                pass
            if raw_t.startswith('NodeSocketObject'):
                if raw_val == '__SUBLAYER_INPUT__':
                    target_in_obj = _get_or_build_merged_input_obj()
                    if target_in_obj is not None:
                        m[ident] = target_in_obj
                        bound_via_socket = True
                        applied_any = True
                elif raw_val:
                    m[ident] = bpy.data.objects.get(str(raw_val))
                    applied_any = True
                else:
                    m[ident] = None
                    applied_any = True
            elif raw_t.startswith('NodeSocketCollection'):
                if raw_val == '__SUBLAYER_INPUT__':
                    if input_col is not None:
                        m[ident] = input_col
                        bound_via_socket = True
                        applied_any = True
                elif raw_val:
                    m[ident] = bpy.data.collections.get(str(raw_val))
                    applied_any = True
                else:
                    m[ident] = None
                    applied_any = True
            elif raw_t.startswith('NodeSocketMaterial'):
                m[ident] = bpy.data.materials.get(str(raw_val)) if raw_val else None
                applied_any = True
            elif raw_t.startswith('NodeSocketBool'):
                existing_bool = None
                try:
                    existing_bool = m[ident]
                except Exception:
                    existing_bool = None
                if type(existing_bool) is int:
                    m[ident] = 1 if raw_val else 0
                else:
                    try:
                        m[ident] = bool(raw_val)
                    except Exception:
                        m[ident] = int(bool(raw_val))
                applied_any = True
            elif raw_t.startswith('NodeSocketInt'):
                m[ident] = int(round(float(raw_val)))
                applied_any = True
            elif raw_t.startswith('NodeSocketFloat'):
                m[ident] = float(raw_val)
                applied_any = True
            elif raw_t.startswith(('NodeSocketVector', 'NodeSocketRotation', 'NodeSocketColor')):
                if isinstance(raw_val, (list, tuple)):
                    _set_mod_array_or_tuple(m, ident, raw_val)
                    applied_any = True
            elif raw_t.startswith('NodeSocketString'):
                m[ident] = str(raw_val) if raw_val is not None else ''
                applied_any = True
        except Exception as exc:
            print(f"ORCHFLOW_BLENDER_GN_PARAM_WARN: {m.name}.{ident} ({raw_t}): {exc}", file=sys.stderr)
    if applied_any:
        modified_gn_mods.append(m)

if imported_geo and not bound_via_socket:
    if gn_obj.type == 'MESH':
        merged_mesh = _build_merged_world_mesh(None)
        if merged_mesh is not None:
            gn_obj.data = merged_mesh
            if gn_obj.parent is not None:
                gn_obj.parent = None
            gn_obj.matrix_world = Matrix.Identity(4)
    elif gn_obj.type in ('CURVE', 'CURVES'):
        match = next((o for o in imported_geo if o.type == gn_obj.type and getattr(o, 'data', None) is not None), None)
        if match is not None:
            gn_obj.data = match.data.copy()
            if gn_obj.parent is not None:
                gn_obj.parent = None
            gn_obj.matrix_world = match.matrix_world.copy()

_unhide_obj(gn_obj)
for m in getattr(gn_obj, 'modifiers', ()):
    if getattr(m, 'type', None) == 'NODES':
        ng = getattr(m, 'node_group', None)
        if ng is not None:
            for k in _socket_map(ng):
                try:
                    val = m[k]
                    if isinstance(val, bpy.types.Collection):
                        _unhide_collection_tree(val)
                    elif isinstance(val, bpy.types.Object):
                        _unhide_obj(val)
                except Exception:
                    pass

for m in modified_gn_mods:
    ng = getattr(m, 'node_group', None)
    if ng is not None and hasattr(ng, 'interface_update'):
        try:
            ng.interface_update(bpy.context)
        except Exception:
            pass
    if getattr(m, 'show_viewport', False):
        try:
            m.show_viewport = False
            m.show_viewport = True
        except Exception:
            pass

if hasattr(getattr(gn_obj, 'data', None), 'update'):
    try:
        gn_obj.data.update()
    except Exception:
        pass
gn_obj.update_tag(refresh={'OBJECT', 'DATA'})
bpy.context.view_layer.update()

try:
    gn_obj["orchflow_blender_object"] = gn_obj.name
except Exception:
    pass

to_select = {gn_obj}
curr = gn_obj.parent
while curr is not None:
    _unhide_obj(curr)
    to_select.add(curr)
    curr = curr.parent

depsgraph = bpy.context.evaluated_depsgraph_get()
depsgraph.update()
proto_data_cache = {}
placements = []
mesh_placement_counts = {}
for inst in depsgraph.object_instances:
    if not getattr(inst, 'is_instance', False):
        continue
    parent_ev = getattr(inst, 'parent', None)
    if parent_ev is None:
        continue
    parent_orig = getattr(parent_ev, 'original', parent_ev)
    if parent_orig != gn_obj:
        continue
    inst_obj = getattr(inst, 'object', None)
    if inst_obj is None or inst_obj.type not in EXPORTABLE_TYPES:
        continue
    eval_data = getattr(inst_obj, 'data', None)
    if eval_data is None:
        continue
    if inst_obj.type == 'MESH' and len(eval_data.polygons) == 0:
        continue
    data_key = (inst_obj.type, eval_data.as_pointer())
    group_key = (parent_orig, data_key)
    placements.append((group_key, eval_data, inst.matrix_world.copy()))
    if material_mode == 'off' and inst_obj.type == 'MESH':
        mesh_placement_counts[group_key] = mesh_placement_counts.get(group_key, 0) + 1

def _copy_eval_mesh(eval_data):
    proto_data = None
    try:
        cand = eval_data.copy()
        if len(cand.vertices) > 0 and len(cand.polygons) > 0:
            proto_data = cand
        else:
            bpy.data.meshes.remove(cand)
    except Exception:
        proto_data = None
    if proto_data is None:
        try:
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(eval_data)
            proto_data = bpy.data.meshes.new("OrchFlowInstProto")
            bm.to_mesh(proto_data)
            bm.free()
            for mat in getattr(eval_data, 'materials', ()):
                proto_data.materials.append(mat)
            if len(proto_data.vertices) == 0 or len(proto_data.polygons) == 0:
                bpy.data.meshes.remove(proto_data)
                proto_data = None
        except Exception:
            proto_data = None
    return proto_data

prototype_collections = {}
instance_folder = None
inst_counter = 0
for group_key, eval_data, transform in placements:
    parent_orig, data_key = group_key
    proto_data = proto_data_cache.get(data_key)
    if proto_data is None:
        if data_key[0] == 'MESH':
            proto_data = _copy_eval_mesh(eval_data)
            if proto_data is None:
                continue
        else:
            try:
                proto_data = eval_data.copy()
            except Exception:
                continue
        proto_data_cache[data_key] = proto_data
    inst_counter += 1
    placement_name = f"{parent_orig.name}__inst_{inst_counter}"
    if mesh_placement_counts.get(group_key, 0) > 1:
        collection = prototype_collections.get(group_key)
        if collection is None:
            collection = bpy.data.collections.new(f"{parent_orig.name} USD prototype")
            prototype = bpy.data.objects.new(f"{parent_orig.name} USD mesh", proto_data)
            collection.objects.link(prototype)
            prototype_collections[group_key] = collection
        dup = bpy.data.objects.new(placement_name, None)
        dup.instance_type = 'COLLECTION'
        dup.instance_collection = collection
    else:
        dup = bpy.data.objects.new(placement_name, proto_data)
    if instance_folder is None:
        instance_folder = bpy.data.objects.new("Instances", None)
        target_scene.collection.objects.link(instance_folder)
        to_select.add(instance_folder)
    target_scene.collection.objects.link(dup)
    dup.parent = instance_folder
    dup.matrix_world = transform
    try:
        dup["orchflow_blender_object"] = parent_orig.name
    except Exception:
        pass
    to_select.add(dup)

if placements:
    ev_gn = gn_obj.evaluated_get(depsgraph)
    ev_mesh = getattr(ev_gn, 'data', None)
    to_select.discard(gn_obj)
    if gn_obj.type == 'MESH' and ev_mesh is not None and len(ev_mesh.polygons) > 0:
        realized_mesh = _copy_eval_mesh(ev_mesh)
        if realized_mesh is not None:
            realized_obj = bpy.data.objects.new(f"{gn_obj.name}__realized", realized_mesh)
            realized_obj.matrix_world = gn_obj.matrix_world.copy()
            try:
                realized_obj["orchflow_blender_object"] = gn_obj.name
            except Exception:
                pass
            target_scene.collection.objects.link(realized_obj)
            to_select.add(realized_obj)
    bpy.context.view_layer.update()

imported_set = set(imported_objs)
for obj in bpy.context.view_layer.objects:
    try:
        obj.select_set((obj in to_select) and (obj not in imported_set))
    except Exception:
        pass

usd_properties = bpy.ops.wm.usd_export.get_rna_type().properties
kwargs = {
    'filepath': usd_path,
    'root_prim_path': '/root',
    'export_meshes': True,
    'export_materials': True,
    'export_lights': False,
    'export_cameras': False,
    'export_curves': True,
    'export_volumes': False,
    'export_hair': True,
    'export_points': True,
    'export_armatures': export_skeletons,
    'export_shapekeys': export_skeletons,
    'export_animation': export_skeletons,
    'only_deform_bones': True,
    'export_normals': True,
    'export_uvmaps': True,
    'export_mesh_colors': True,
    'generate_preview_surface': True,
    'export_textures_mode': 'KEEP',
    'relative_paths': False,
    'convert_world_material': False,
    'use_instancing': True,
    'evaluation_mode': 'VIEWPORT',
    'export_subdivision': 'BEST_MATCH',
    'export_custom_properties': True,
    'author_blender_name': True,
    'selected_objects_only': True,
}
if 'convert_orientation' in usd_properties:
    kwargs['convert_orientation'] = True
for k in list(kwargs.keys()):
    if k not in usd_properties:
        del kwargs[k]

res = bpy.ops.wm.usd_export(**kwargs)
if 'FINISHED' not in res:
    raise RuntimeError(f'bpy.ops.wm.usd_export returned {res}')

mat_bundles = {}
if material_mode != 'off':
    mat_bundles = {
        'auto': _extract_blender_materials(target_scene, 'auto'),
        'octane': _extract_blender_materials(target_scene, 'octane'),
        'cycles': _extract_blender_materials(target_scene, 'cycles'),
    }
library_dirs = []
for lib in getattr(bpy.data, 'libraries', ()):
    lfp = getattr(lib, 'filepath', '') or ''
    if lfp:
        try:
            ldir = os.path.dirname(os.path.abspath(bpy.path.abspath(lfp)))
            if ldir and ldir not in library_dirs:
                library_dirs.append(ldir)
        except Exception:
            pass
print('\nORCHFLOW_BLENDER_META:' + json.dumps({
    'scene': target_scene.name,
    'libraryDirs': library_dirs,
}), flush=True)
if mat_bundles:
    print('\nORCHFLOW_BLENDER_MATERIALS:' + json.dumps(mat_bundles), flush=True)
print('\nORCHFLOW_BLENDER_EXPORT:SUCCESS', flush=True)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
"""
        temp_py_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', encoding='utf-8', delete=False) as py_tmp:
                py_tmp.write(py_script)
                temp_py_path = py_tmp.name
            cmd = [blender_exe, "--background"]
            if material_mode == 'off':
                cmd.append("--factory-startup")
            cmd.extend([blend_path, "--python-exit-code", "1", "--python", temp_py_path])
            payload = json.dumps({
                "usdPath": temp_out_usd,
                "inputUsdPath": temp_input_usd,
                "gnObject": gn_object,
                "gnParams": gn_params or {},
                "materialMode": material_mode,
                "exportSkeletons": export_skeletons,
                "sceneName": scene_name,
            })
            try:
                returncode, stdout, stderr = _run_blender_extract_process(cmd, payload)
            finally:
                report_status("")
            if returncode != 0 or 'ORCHFLOW_BLENDER_EXPORT:SUCCESS' not in stdout:
                raise RuntimeError(f"Blender Geometry Nodes execution failed: {stderr} {stdout}")
            if not os.path.isfile(temp_out_usd) or os.path.getsize(temp_out_usd) == 0:
                raise RuntimeError(f"Blender Geometry Nodes produced no USD output for {gn_object}")
            resolved_scene = ""
            library_dirs = []
            mat_bundles = {}
            for line in stdout.splitlines():
                if line.startswith("ORCHFLOW_BLENDER_META:"):
                    try:
                        meta = json.loads(line[len("ORCHFLOW_BLENDER_META:"):].strip())
                        resolved_scene = str(meta.get("scene") or "")
                        library_dirs = [str(d) for d in (meta.get("libraryDirs") or []) if d]
                    except Exception:
                        pass
                elif line.startswith("ORCHFLOW_BLENDER_MATERIALS:"):
                    try:
                        mat_bundles, _ = json.JSONDecoder().raw_decode(line[len("ORCHFLOW_BLENDER_MATERIALS:"):].lstrip())
                    except Exception:
                        pass

            temp_layer = Sdf.Layer.FindOrOpen(temp_out_usd)
            if not temp_layer:
                raise RuntimeError("Failed to read Geometry Nodes USD output from Blender")
            blend_dir = os.path.dirname(os.path.abspath(blend_path))
            search_dirs = [blend_dir] + [d for d in library_dirs if d != blend_dir]

            def _anchor_asset_path(p):
                if not p or os.path.isabs(p) or p.startswith('anon:'):
                    return p
                for base_d in search_dirs:
                    cand = os.path.abspath(os.path.join(base_d, p))
                    if os.path.exists(cand) or (
                        UsdShade.UdimUtils.IsUdimIdentifier(cand)
                        and UsdShade.UdimUtils.ResolveUdimTilePaths(cand, temp_layer)
                    ):
                        return cand
                return p

            UsdUtils.ModifyAssetPaths(temp_layer, _anchor_asset_path)
            raw_layer = Sdf.Layer.CreateAnonymous('blender_gn_raw.usdc')
            raw_layer.TransferContent(temp_layer)
            del temp_layer

            has_materials = bool(mat_bundles)
            tmp_u = f"{disk_usdc[:-5]}.tmp.{os.getpid()}.usdc"
            tmp_j = f"{disk_json[:-5]}.tmp.{os.getpid()}.json"
            try:
                os.makedirs(cache_dir, exist_ok=True)
                raw_layer.Export(tmp_u)
                with open(tmp_j, 'w', encoding='utf-8') as f:
                    json.dump({
                        'scene': resolved_scene,
                        'gnObject': gn_object,
                        'hasMaterials': has_materials,
                        'matBundles': mat_bundles,
                    }, f)
                os.replace(tmp_u, disk_usdc)
                os.replace(tmp_j, disk_json)
                _remove_blender_mtlx_disk_caches(disk_usdc)
                _prune_disk_caches(keep_paths=(disk_usdc, disk_json))
            except Exception:
                for leftover in (tmp_u, tmp_j):
                    if os.path.isfile(leftover):
                        try:
                            os.remove(leftover)
                        except Exception:
                            pass

            stage = _wrap_gn_layer(raw_layer, mat_bundles)
            while len(_BLENDER_GN_STAGE_CACHE) >= _MAX_BLENDER_GN_STAGE_CACHE:
                _BLENDER_GN_STAGE_CACHE.pop(next(iter(_BLENDER_GN_STAGE_CACHE)))
            _BLENDER_GN_STAGE_CACHE[mem_cache_key] = stage
            return stage
        finally:
            for tmp_path in (temp_out_usd, temp_py_path):
                if tmp_path and os.path.isfile(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
    finally:
        if temp_input_usd and os.path.isfile(temp_input_usd):
            try:
                os.remove(temp_input_usd)
            except Exception:
                pass


def _generated_stage_cache_versions(nodes):
    versions = {}
    for node in nodes:
        op = node.get('operation')
        if op == 'blender':
            versions['blenderStageMetricsVersion'] = 1
        if op == 'backgroundPlane':
            versions['backgroundPlaneMaterialVersion'] = 4
        if op == 'globalskin':
            versions['globalSkinShaderVersion'] = 4
        if op == 'material_bind':
            versions['materialBindLibraryVersion'] = 2
        if node.get('mdSolidify'):
            versions['garmentSolidifyVersion'] = 3
        if node.get('mdGarmentCache'):
            versions['mdGarmentCacheVersion'] = 1
        hdri = node.get('hdri')
        if isinstance(hdri, dict) and hdri.get('blur'):
            versions['hdriBlurVersion'] = 2
        if op in ('character', 'pose'):
            versions['animAlignSurfaceHairVersion'] = 2
            versions['rigidHeadGroomVersion'] = 2
        if op == 'character':
            versions['characterInheritanceVersion'] = 2
            if any(row.get('transferWeights') for row in (node.get('character') or {}).get('skinnedClothing') or []):
                versions['clothingBindPoseVersion'] = 2
            if (node.get('character') or {}).get('jointAttachments'):
                versions['jointAttachmentAxesVersion'] = 1
        if op in ('hair', 'fur'):
            versions['surfaceBindingPersistVersion'] = 4
        if op == 'hair':
            versions['staticBoundHairSampleVersion'] = 2
            if (node.get('hair') or {}).get('surfaceBindings') or (node.get('hair') or {}).get('surfaceMeshPath'):
                versions['posedSurfaceBindingVersion'] = 1
            if (node.get('hair') or {}).get('hairLocks'):
                versions['hairLockSurfaceVersion'] = 6
        if op == 'character' and (node.get('character') or {}).get('headGrooms'):
            versions['headGroomSurfaceTargetVersion'] = 1
    return versions


def _compiled_graph_cache_paths(graph, needed, lookup, files, target, frame=0.0):
    import hashlib, json, tempfile
    cache_dir = os.path.join(tempfile.gettempdir(), 'sublayer_graph_cache')
    dep_stamps = []
    for nid in sorted(needed):
        n = lookup[nid]
        dep_stamps.extend(_pose_dependency_stamps(n, files))
        for key_name in ('inputDependencyId', 'publishedDependencyId', 'nativeProjectDependencyId', 'mdBridgeDependencyId', 'mdGarmentCacheDependencyId'):
            did = n.get(key_name)
            if did and did in files:
                p = files[did]
                np_path = os.path.normcase(os.path.realpath(p))
                if os.path.isfile(np_path):
                    ext = os.path.splitext(np_path)[1].lower()
                    mt = _sublayer_project_stamp(np_path) if ext in ('.sublayer', '.orchflow') else os.path.getmtime(np_path)
                    sz = os.path.getsize(np_path)
                else:
                    mt, sz = 0.0, -1
                dep_stamps.append((did, np_path, mt, sz))
        for ov in (n.get('assetOverrides') or []):
            did = ov.get('replacementDependencyId') if isinstance(ov, dict) else None
            if did and did in files:
                p = files[did]
                np_path = os.path.normcase(os.path.realpath(p))
                mt = os.path.getmtime(np_path) if os.path.isfile(np_path) else 0.0
                sz = os.path.getsize(np_path) if os.path.isfile(np_path) else -1
                dep_stamps.append((did, np_path, mt, sz))
    payload = {
        'v': 2 if any(lookup[nid].get('operation') == 'blender' for nid in needed) else 1,
        'target': target,
        'nodes': [lookup[nid] for nid in sorted(needed)],
        'edges': sorted(
            [e for e in (graph.get('edges') or []) if e.get('source') in needed and e.get('target') in needed],
            key=lambda e: str(e.get('id') or ''),
        ),
        'deps': sorted(set(dep_stamps)),
    }
    procedural = [(nid, _material_cache_signature(graph, lookup[nid])) for nid in sorted(needed)]
    procedural = [(nid, signature) for nid, signature in procedural if signature]
    if procedural:
        payload['procedural'] = procedural
    if any(entry[1].lower().endswith(('.sublayer', '.orchflow')) for entry in dep_stamps):
        payload['nestedProjectVersion'] = 9
    if any(entry[1].lower().endswith('.fbx') for entry in dep_stamps):
        payload['fbxImportVersion'] = 2
    if any(entry[1].lower().endswith('.obj') for entry in dep_stamps):
        payload['objMaterialVersion'] = 2
    payload.update(_generated_stage_cache_versions(lookup[nid] for nid in needed))
    if any(lookup[nid].get('operation') == 'hair' and any((lookup[nid].get('hair') or {}).get(key) for key in ('hairLocks', 'surfaceBindings', 'surfaceMeshPath')) for nid in needed):
        payload['hairLockFrame'] = float(frame)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:32]
    return cache_dir, os.path.join(cache_dir, f"{digest}.usdc"), os.path.join(cache_dir, f"{digest}.json")


def _load_compiled_graph_cache(cache_usdc, cache_json):
    import json
    from pxr import Sdf, Usd
    if not (os.path.isfile(cache_usdc) and os.path.isfile(cache_json)):
        return None, None, None
    try:
        with open(cache_json, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        if isinstance(meta, dict) and 'stats' in meta:
            stats = meta['stats']
            mx_sel = meta.get('mxSelections') or {}
        else:
            stats = meta
            mx_sel = {}
        disk_layer = Sdf.Layer.FindOrOpen(cache_usdc)
        if not disk_layer:
            return None, None, None
        mem_layer = Sdf.Layer.CreateAnonymous('compiled_graph_cache.usdc')
        mem_layer.TransferContent(disk_layer)
        del disk_layer
        stage = Usd.Stage.Open(mem_layer)
        if stage is None:
            return None, None, None
        tex_existing, tex_missing = _stage_cache_asset_deps(stage)
        if tex_missing:
            return None, None, None
        _touch_cache_file(cache_usdc)
        _touch_cache_file(cache_json)
        for tex_p in tex_existing:
            _touch_cache_file(tex_p)
        return stage, stats, mx_sel
    except Exception:
        return None, None, None


def _save_compiled_graph_cache(cache_dir, cache_usdc, cache_json, stage, stats, mx_selections=None):
    import json
    tmp_usdc = f"{cache_usdc}.tmp.{os.getpid()}.usdc"
    tmp_json = f"{cache_json}.tmp.{os.getpid()}.json"
    try:
        os.makedirs(cache_dir, exist_ok=True)
        flat = stage.Flatten()
        if not flat or not flat.Export(tmp_usdc):
            raise RuntimeError('Export failed')
        meta = {'stats': stats, 'mxSelections': mx_selections or {}}
        with open(tmp_json, 'w', encoding='utf-8') as f:
            json.dump(meta, f)
        os.replace(tmp_usdc, cache_usdc)
        os.replace(tmp_json, cache_json)
        usdc_files = [
            os.path.join(cache_dir, name)
            for name in os.listdir(cache_dir)
            if name.endswith('.usdc') and '.tmp.' not in name
        ]
        if len(usdc_files) > 12:
            usdc_files.sort(key=lambda p: os.path.getmtime(p))
            for old_usdc in usdc_files[:-12]:
                old_json = old_usdc[:-5] + '.json'
                for p in (old_usdc, old_json):
                    if os.path.isfile(p):
                        try:
                            os.remove(p)
                        except Exception:
                            pass
    except Exception:
        for p in (tmp_usdc, tmp_json):
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


_OP_DISPLAY_NAMES = {
    'source': 'Source',
    'blender': 'Blender',
    'materialx': 'MaterialX',
    'materialBind': 'Material Bind',
    'hair': 'Hair',
    'fur': 'Fur',
    'eyebrow': 'Eyebrow',
    'cache_edit': 'Cache Sculptor',
    'scatter': 'Scatter',
    'instancer': 'Instancer',
    'pose': 'Pose',
    'character': 'Character',
    'metahuman': 'MetaHuman',
    'globalskin': 'GlobalSkin',
    'hdri': 'HDRI',
    'light': 'Light',
    'fog': 'Fog',
    'camera': 'Camera',
    'transform': 'Transform',
    'restructure': 'Restructure',
    'delete': 'Delete',
    'group': 'Group',
    'application': 'Application',
    'substance_painter': 'Substance Painter',
    'marvelous_designer': 'Marvelous Designer',
    'assetOverride': 'Asset Override',
    'postfx': 'PostFX',
    'animation': 'Animation',
    'output': 'Output',
}


def _node_progress_label(node):
    op = str((node or {}).get('operation') or '').strip()
    op_name = _OP_DISPLAY_NAMES.get(op, op.replace('_', ' ').title() if op else 'Node')
    label = str((node or {}).get('label') or (node or {}).get('name') or '').strip()
    if label and label.lower() != op_name.lower():
        return f"{op_name} '{label}'"
    return op_name


@contextmanager
def _skip_non_mesh_simulation(*, skip_hair=True):
    prev_skip = globals().get('_SKIP_SIMULATION', False)
    prev_hair = globals().get('_SKIP_HAIR_GENERATION', False)
    globals()['_SKIP_SIMULATION'] = True
    if skip_hair:
        globals()['_SKIP_HAIR_GENERATION'] = True
    try:
        yield
    finally:
        globals()['_SKIP_SIMULATION'] = prev_skip
        globals()['_SKIP_HAIR_GENERATION'] = prev_hair


def _node_disk_cache_path(sig):
    cache_dir = _shared_cache_dir('nodes')
    return cache_dir, os.path.join(cache_dir, f"node_{sig[:32]}.usdc")


def _load_node_disk_cache(cache_usdc):
    from pxr import Sdf, Usd
    if not os.path.isfile(cache_usdc):
        return None
    try:
        disk_layer = Sdf.Layer.FindOrOpen(cache_usdc)
        if not disk_layer:
            return None
        mem_layer = Sdf.Layer.CreateAnonymous('node_disk_cache.usdc')
        mem_layer.TransferContent(disk_layer)
        del disk_layer
        _touch_cache_file(cache_usdc)
        stage = Usd.Stage.Open(mem_layer)
        if stage is None:
            return None
        tex_existing, tex_missing = _stage_cache_asset_deps(stage)
        if tex_missing:
            return None
        for tex_p in tex_existing:
            _touch_cache_file(tex_p)
        return stage
    except Exception:
        return None


def _save_node_disk_cache(cache_dir, cache_usdc, stage):
    tmp_usdc = f"{cache_usdc}.tmp.{os.getpid()}.usdc"
    try:
        os.makedirs(cache_dir, exist_ok=True)
        flat = stage.Flatten()
        if not flat or not flat.Export(tmp_usdc):
            raise RuntimeError('Export failed')
        os.replace(tmp_usdc, cache_usdc)
        node_files = [
            os.path.join(cache_dir, name)
            for name in os.listdir(cache_dir)
            if name.startswith('node_') and name.endswith('.usdc') and '.tmp.' not in name
        ]
        if len(node_files) > 24:
            node_files.sort(key=lambda p: os.path.getmtime(p))
            for old_usdc in node_files[:-24]:
                if os.path.isfile(old_usdc):
                    try:
                        os.remove(old_usdc)
                    except Exception:
                        pass
    except Exception:
        if os.path.isfile(tmp_usdc):
            try:
                os.remove(tmp_usdc)
            except Exception:
                pass


def has_guided_strands(graph):
    return any(n.get("operation") == "hair" and (n.get("hair") or {}).get("postEffect")
               for n in (graph or {}).get("nodes", []))


def is_live_hair_node(node):
    hair = node.get('hair')
    return (
        node.get('operation') == 'hair' and isinstance(hair, dict)
        and bool(hair.get('simEnabled')) and hair.get('simMode', 'static') in ('static', 'groom_only')
    )


def editable_hair_node_id(graph, selected_id):
    if not graph:
        return None
    node_id = selected_id or graph.get('targetNodeId')
    return next((n['id'] for n in graph.get('nodes', [])
                 if n.get('id') == node_id and is_live_hair_node(n)), None)


def groom_frame_view(request):
    """View settings that must match before reusing a committed brush frame."""
    transient = (
        'graph', 'graphKey', 'hairBrush', 'cacheBrush', 'interactive', 'cameraAnchor', 'pick', 'reload',
        'viewportImageId', 'presentedViewportImageId',
    )
    return {name: value for name, value in request.items() if name not in transient}


def graph_after_groom_commit(graph, node_id, deltas):
    """Expected project graph after accepting a stroke on the previewed Hair node."""
    nodes = graph.get('nodes', [])
    lookup = {node['id']: node for node in nodes}
    target = graph.get('targetNodeId')
    visited = set()
    # Single-input shading, lighting, atmosphere, and post overlays preserve the
    # curve prim paths, geometry, and transforms. Live point/topology edits already
    # reach those same prims without needing a full OpenUSD graph recompile.
    geometry_passthrough = (
        'output', 'camera', 'materialx', 'material_bind', 'globalskin',
        'hdri', 'light', 'fog', 'postfx', 'sky', 'environment',
    )
    while target != node_id:
        if target in visited or lookup.get(target, {}).get('operation') not in geometry_passthrough:
            return None
        visited.add(target)
        inputs = [edge['source'] for edge in graph.get('edges', []) if edge['target'] == target]
        if len(inputs) != 1:
            return None
        target = inputs[0]
    for index, node in enumerate(nodes):
        if node.get('id') == node_id and is_live_hair_node(node):
            hair = dict(node['hair'])
            if deltas:
                hair['groomDeltas'] = deltas
            else:
                hair.pop('groomDeltas', None)
            return {**graph, 'nodes': [*nodes[:index], {**node, 'hair': hair}, *nodes[index + 1:]]}
    return None


def open_hair_preview_stage(stage, graph):
    """Keep interactive opinions out of compiler caches and shared root layers."""
    if not graph or not any(is_live_hair_node(n) for n in graph.get('nodes', [])):
        return stage
    from pxr import Sdf, Usd

    session = Sdf.Layer.CreateAnonymous('hair-preview.usda')
    session.subLayerPaths = [stage.GetSessionLayer().identifier]
    preview = Usd.Stage.OpenMasked(
        stage.GetRootLayer(), session, stage.GetPathResolverContext(),
        stage.GetPopulationMask(), Usd.Stage.LoadNone,
    )
    preview.SetLoadRules(stage.GetLoadRules())
    preview.SetEditTarget(session)
    return preview


def compile_graph(graph, reload=False, *, frame=0.0, live_transforms=None, live_poses=None, live_grooms=None, mx_selections_out=None, interactive_hair=False, bounds_preview=False, _disk_cache_threshold=0.35, reload_node_id=None):
    import time
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils
    compile_start = time.perf_counter()
    targeted_reload_id = str(reload_node_id).strip() if (reload and reload_node_id) else None
    if reload and not targeted_reload_id:
        _NODE_RESULT_CACHE.clear()
        _NODE_MX_SELECTIONS_CACHE.clear()
        _GOZ_PARSE_CACHE.clear()
        _MATERIAL_SELECTION_CACHE.clear()
        _STAGE_TRAITS_CACHE.clear()
    report_status("OpenUSD: Compiling scene graph...")
    if not isinstance(graph, dict):
        raise ValueError('USD graph must be an object')
    graph = resolve_scene_parameters(graph, frame)
    nodes, edges, dependencies = graph.get('nodes', []), graph.get('edges', []), graph.get('dependencies', [])
    if len(nodes) > 10000 or len(edges) > 50000 or len(dependencies) > 100000:
        raise ValueError('USD graph exceeds limits')
    lookup = {n['id']: n for n in nodes}
    files = {d['id']: d['path'] for d in dependencies}
    if len(lookup) != len(nodes) or len(files) != len(dependencies):
        raise ValueError('Duplicate graph node/dependency IDs')
    target = graph.get('targetNodeId')
    if target not in lookup:
        raise ValueError('Select a graph node to preview')
    incoming = {id: [] for id in lookup}
    outgoing = {id: [] for id in lookup}
    degree = {id: 0 for id in lookup}
    edge_ids = set()
    for edge in edges:
        source, destination = edge['source'], edge['target']
        if source not in lookup or destination not in lookup or edge['id'] in edge_ids:
            raise ValueError('Dangling or duplicate USD graph edge')
        edge_ids.add(edge['id'])
        incoming[destination].append(edge)
        outgoing[source].append(destination)
        degree[destination] += 1
    queue = [id for id in lookup if degree[id] == 0]
    order = []
    while queue:
        id = queue.pop()
        order.append(id)
        for destination in outgoing[id]:
            degree[destination] -= 1
            if degree[destination] == 0:
                queue.append(destination)
    if len(order) != len(nodes):
        raise ValueError('USD graph contains a cycle')
    downstream_hair = set()
    hair_descendants = set()
    for nid in order:
        if any(lookup[e['source']]['operation'] == 'hair' or e['source'] in hair_descendants for e in incoming[nid]):
            hair_descendants.add(nid)
            if lookup[nid]['operation'] == 'hair':
                downstream_hair.add(nid)
    live_node_ids = set()
    live_carrier_nodes = set()
    if live_transforms is not None:
        l_stack = [target]
        l_seen = set()
        while l_stack:
            cid = l_stack.pop()
            if cid in l_seen:
                continue
            l_seen.add(cid)
            c_op = lookup[cid]['operation']
            if c_op not in LIVE_TRANSFORM_PASSTHROUGH_OPS:
                continue
            if c_op == 'transform':
                live_node_ids.add(cid)
                live_transforms[cid] = []
            for edge in incoming[cid]:
                l_stack.append(edge['source'])
        if live_node_ids:
            f_stack = list(live_node_ids)
            while f_stack:
                fid = f_stack.pop()
                if fid in live_carrier_nodes or fid not in l_seen:
                    continue
                live_carrier_nodes.add(fid)
                for dst in outgoing[fid]:
                    if dst in l_seen:
                        f_stack.append(dst)
    def _resolve_disk_cache_path(n):
        raw = str(n.get('diskCachePath') or '').strip()
        if not raw:
            return ''
        if os.path.isabs(raw):
            return raw
        proj_dir = str(graph.get('projectDir') or '').strip()
        if proj_dir:
            return os.path.normpath(os.path.join(proj_dir, raw))
        return raw

    needed, stack = set(), [target]
    while stack:
        id = stack.pop()
        if id in needed:
            continue
        needed.add(id)
        disk_cache_path = _resolve_disk_cache_path(lookup[id])
        if disk_cache_path and os.path.isfile(disk_cache_path):
            continue
        # Published application output is an existing external publication, not
        # an adapter execution. Its upstream graph is not executed again here.
        if lookup[id]['operation'] not in ('application', 'substance_painter', 'marvelous_designer') or lookup[id].get('liveAdjustment') or lookup[id].get('mdBridgeDependencyId') or lookup[id].get('mdGarmentCacheDependencyId'):
            stack.extend(edge['source'] for edge in incoming[id])
    live_pose_carriers = set()
    if live_poses is not None:
        lp_stack = [nid for nid in needed if lookup[nid].get('operation') == 'pose']
        while lp_stack:
            pid = lp_stack.pop()
            if pid in live_pose_carriers or pid not in needed:
                continue
            live_pose_carriers.add(pid)
            for dst in outgoing[pid]:
                if dst in needed:
                    lp_stack.append(dst)
    keepalive, assets, results = [], {}, {}
    override_cache = {}
    fur_bounds_nodes = set()
    if bounds_preview:
        bounds_passthrough = set()
        for nid in reversed(order):
            if nid not in needed or not all(dst in bounds_passthrough for dst in outgoing[nid] if dst in needed):
                continue
            op = lookup[nid]['operation']
            if op in ('output', 'camera', 'light', 'materialx'):
                bounds_passthrough.add(nid)
            elif op == 'fur' and len(incoming[nid]) == 1:
                fur_bounds_nodes.add(nid)
    # Reverse topological pass: compute prim paths guaranteed to be deactivated by
    # downstream Delete nodes along every path to `target`. Conservative across
    # multi-input merges, scatter, and instancer (which remap prim namespaces).
    def _is_path_deleted(prim_path, deleted_set):
        if not deleted_set or not prim_path:
            return False
        norm = str(prim_path).rstrip('/')
        if not norm:
            return False
        if norm in deleted_set:
            return True
        for d in deleted_set:
            if norm.startswith(d + '/'):
                return True
        return False

    downstream_deleted = {}
    _node_deleted_out = {}
    _NAMESPACE_REMAP_OPS = ('instancer', 'scatter')
    for nid in reversed(order):
        if nid not in needed:
            continue
        if nid == target:
            post_del = set()
        else:
            needed_outs = [dst for dst in outgoing[nid] if dst in needed]
            if not needed_outs:
                post_del = set()
            else:
                branch_sets = []
                for dst in needed_outs:
                    dst_op = lookup[dst]['operation']
                    if len(incoming[dst]) > 1 or dst_op in _NAMESPACE_REMAP_OPS:
                        branch_sets.append(set())
                    else:
                        branch_sets.append(_node_deleted_out.get(dst, set()))
                post_del = set.intersection(*branch_sets) if branch_sets else set()
        downstream_deleted[nid] = post_del
        out_del = set(post_del)
        if lookup[nid]['operation'] == 'delete':
            for dp in (lookup[nid].get('deletePaths') or []):
                if isinstance(dp, str):
                    ndp = dp.strip().rstrip('/')
                    if ndp.startswith('/'):
                        out_del.add(ndp)
        _node_deleted_out[nid] = out_del
    live_hair_nodes = {nid for nid in needed if interactive_hair and is_live_hair_node(lookup[nid])}
    can_disk_cache = (
        not bounds_preview
        and not live_node_ids
        and not live_hair_nodes
        and all(lookup[nid].get('loadPayloads', True) is not False for nid in needed)
        and not any(lookup[nid].get('useAsPayload') or 'sourceFrame' in lookup[nid] for nid in needed)
        and not any(lookup[nid].get('sourceReplacements') or lookup[nid].get('sourcePassThrough') is False for nid in needed)
        and not any(lookup[nid].get('operation') in ('blender', 'metahuman', 'instancer', 'fog', 'fur', 'animation', 'globalskin') for nid in needed)
        and not any(entry.get('bvh') is not None for nid in needed
                    for entry in (lookup[nid].get('pose') or {}).get('entries', []))
        and not any(str(files.get(lookup[nid].get('inputDependencyId'), '')).lower().endswith('.bvh') for nid in needed)
        and not any(lookup[nid].get('operation') in ('application', 'substance_painter', 'marvelous_designer') and lookup[nid].get('liveAdjustment') for nid in needed)
        and not any(lookup[nid].get('operation') == 'cache_edit' and (lookup[nid].get('cacheEdit') or {}).get('simEnabled') for nid in needed)
        and not (
            live_grooms is not None
            and any(
                lookup[nid].get('operation') == 'character'
                and (
                    (lookup[nid].get('character') or {}).get('jointAttachments')
                    or (lookup[nid].get('character') or {}).get('headGrooms')
                )
                for nid in needed
            )
        )
    )
    graph_cache_paths = _compiled_graph_cache_paths(graph, needed, lookup, files, target, frame) if can_disk_cache else None
    if reload and graph_cache_paths is not None:
        for p in (graph_cache_paths[1], graph_cache_paths[2]):
            if os.path.isfile(p):
                try:
                    os.remove(p)
                except Exception:
                    pass
    elif graph_cache_paths is not None:
        cached_stage, cached_stats, cached_mx = _load_compiled_graph_cache(graph_cache_paths[1], graph_cache_paths[2])
        if cached_stage is not None and cached_stats is not None:
            report_status(f"Loading cached scene graph ({_node_progress_label(lookup[target])})...")
            if live_transforms is not None:
                live_transforms.clear()
            if mx_selections_out is not None and cached_mx:
                mx_selections_out.update(cached_mx)
            return cached_stage, [cached_stage], cached_stats

    reload_nodes = None
    if targeted_reload_id and targeted_reload_id in lookup:
        reload_nodes = set()
        r_stack = [targeted_reload_id]
        while r_stack:
            curr = r_stack.pop()
            if curr in reload_nodes:
                continue
            reload_nodes.add(curr)
            r_stack.extend(outgoing[curr])
    elif reload and targeted_reload_id:
        # Unknown reloadNodeId: fall back to full reload so we never serve stale data.
        _NODE_RESULT_CACHE.clear()
        _NODE_MX_SELECTIONS_CACHE.clear()
        _GOZ_PARSE_CACHE.clear()
        _MATERIAL_SELECTION_CACHE.clear()
        _STAGE_TRAITS_CACHE.clear()

    def empty_stage(load=Usd.Stage.LoadAll):
        stage = Usd.Stage.CreateInMemory(load=load)
        root = UsdGeom.Xform.Define(stage, '/Scene')
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.SetTimeCodesPerSecond(24);stage.SetFramesPerSecond(24)
        keepalive.append(stage)
        return stage, root

    def _source_up_rotation(axis_token, source_stage, front_token='preserve'):
        import math
        resolved = axis_token if axis_token and axis_token != 'preserve' else str(UsdGeom.GetStageUpAxis(source_stage))
        rot = Gf.Matrix4d(1)
        if resolved == 'Z':
            rot.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -90))
        elif resolved == '-Z':
            rot.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
        elif resolved == '-Y':
            rot.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 180))
        elif resolved == 'X':
            rot.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 90))
        elif resolved == '-X':
            rot.SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -90))
        elif resolved not in ('Y', 'preserve'):
            raise ValueError(f'Unsupported source up-axis: {resolved}')
        if front_token and front_token != 'preserve':
            axis_dirs = {
                'X': Gf.Vec3d(1, 0, 0), '-X': Gf.Vec3d(-1, 0, 0),
                'Y': Gf.Vec3d(0, 1, 0), '-Y': Gf.Vec3d(0, -1, 0),
                'Z': Gf.Vec3d(0, 0, 1), '-Z': Gf.Vec3d(0, 0, -1),
            }
            if front_token not in axis_dirs:
                raise ValueError(f'Unsupported source front-axis: {front_token}')
            v_up = rot.TransformDir(axis_dirs[front_token])
            if abs(v_up[0]) < 1e-6 and abs(v_up[2]) < 1e-6:
                raise ValueError('Source front axis cannot be parallel to up axis')
            yaw_deg = -math.degrees(math.atan2(v_up[0], v_up[2]))
            front_rot = Gf.Matrix4d(1)
            front_rot.SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), yaw_deg))
            rot = rot * front_rot
        return rot

    def wrap_source_stage(source, instanced=True, norm_path=None, mtime=0.0, axis='preserve', front_axis='preserve', node_scale=1.0, load_payloads=True, use_as_payload=False, preserve_scene_root=False):
        stage_load = Usd.Stage.LoadAll if load_payloads else Usd.Stage.LoadNone
        roots = list(source.GetPseudoRoot().GetChildren())
        if not roots:
            raise ValueError(f'USD input has no root prims')
        if len(roots) == 1:
            reference_layer, reference_prim = source.GetRootLayer(), roots[0].GetPath()
        else:
            multi_key = (norm_path, bool(load_payloads)) if norm_path else None
            multi_entry = _MULTI_ROOT_CACHE.get(multi_key) if multi_key else None
            if multi_entry and multi_entry[0] == mtime:
                reference_layer, reference_prim = multi_entry[1], multi_entry[2]
                keepalive.append(reference_layer)
            else:
                # A USD reference cannot target the pseudo-root. Normalize a private
                # layer-stack snapshot once per distinct multi-root asset so sibling
                # material bindings stay in the same namespace. References/payloads/
                # variants stay composition arcs; no external layer is edited.
                layer = UsdUtils.FlattenLayerStack(source)
                prepared = Usd.Stage.Open(layer, load=stage_load)
                if any(not local.anonymous for local in prepared.GetLayerStack()):
                    raise ValueError('Multi-root normalization requires private anonymous layers')
                name = '_OrchFlowAsset'
                while prepared.GetPrimAtPath('/' + name):
                    name += '_'
                container = UsdGeom.Xform.Define(prepared, '/' + name)
                for root in roots:
                    editor = Usd.NamespaceEditor(prepared)
                    editor.MovePrimAtPath(root.GetPath(), Sdf.Path('/' + name).AppendChild(root.GetName()))
                    if not editor.CanApplyEdits() or not editor.ApplyEdits():
                        raise ValueError('This multi-root USD cannot be safely namespaced for preview')
                prepared.SetDefaultPrim(container.GetPrim())
                reference_layer, reference_prim = layer, container.GetPath()
                if multi_key:
                    while len(_MULTI_ROOT_CACHE) >= _MAX_MULTI_ROOT_CACHE:
                        _MULTI_ROOT_CACHE.pop(next(iter(_MULTI_ROOT_CACHE)), None)
                    _MULTI_ROOT_CACHE[multi_key] = (mtime, reference_layer, reference_prim)
                keepalive.extend([layer, prepared])
        stage, _ = empty_stage(load=stage_load)
        ratio = stage.GetTimeCodesPerSecond() / source.GetTimeCodesPerSecond()
        stage.SetStartTimeCode(source.GetStartTimeCode() * ratio)
        stage.SetEndTimeCode(source.GetEndTimeCode() * ratio)
        conversion = UsdGeom.Xformable(stage.GetDefaultPrim())
        import math
        if isinstance(node_scale, bool) or not isinstance(node_scale, (int, float)) or not math.isfinite(node_scale) or node_scale <= 0:
            raise ValueError(f'Invalid source scale: {node_scale}')
        scale = Gf.Matrix4d().SetScale(UsdGeom.GetStageMetersPerUnit(source) * float(node_scale))
        rotation = _source_up_rotation(axis, source, front_axis)
        preserve_root = preserve_scene_root and reference_prim == Sdf.Path('/Scene')
        prim = stage.GetDefaultPrim() if preserve_root else stage.OverridePrim(Sdf.Path('/Scene').AppendChild(reference_prim.name))
        if use_as_payload:
            prim.GetPayloads().AddPayload(reference_layer.identifier, reference_prim)
        else:
            prim.GetReferences().AddReference(reference_layer.identifier, reference_prim)
        if preserve_root:
            prepend_root_transform(prim, scale * rotation, 'sourceUnits')
        else:
            if scale * rotation != Gf.Matrix4d(1):
                conversion.AddTransformOp(opSuffix='sourceUnits').Set(scale * rotation)
            mark_reference_instanceable(prim, source, enable=instanced)
        return stage

    def source_stage(
        dependency_id,
        instanced=True,
        axis='preserve',
        front_axis='preserve',
        node_scale=1.0,
        load_payloads=True,
        use_as_payload=False,
        megascans_lod=0,
        megascans_resolution='auto',
        megascans_normal_convention='opengl',
        source_variable_overrides=None,
        source_project_follow_pin=False,
        source_conversion_preserve_root=False,
        source_frame=None,
        unify_obj_material=False,
        reload_override=None,
    ):
        if not dependency_id or dependency_id not in files:
            raise ValueError('Source USD or published USD file link is missing')
        path = files[dependency_id]
        norm_path = os.path.normcase(os.path.realpath(path))
        ext = os.path.splitext(norm_path)[1].lower()
        if ext == '.bvh':
            # BVH carries motion only. Pose owns its coordinate calibration.
            axis, front_axis, node_scale = 'preserve', 'preserve', 1.0
            instanced, load_payloads, use_as_payload = False, True, False
        project_source = ext in ('.sublayer', '.orchflow') or (ext == '.json' and source_project_follow_pin)
        if project_source:
            mtime = _sublayer_project_stamp(norm_path) if os.path.exists(norm_path) else 0.0
        else:
            mtime = os.path.getmtime(norm_path) if os.path.exists(norm_path) else 0.0
        load_flag = bool(load_payloads)
        payload_flag = bool(use_as_payload)
        ms_opts = (
            (int(megascans_lod or 0), str(megascans_resolution or 'auto'), str(megascans_normal_convention or 'opengl'))
            if ext == '.json'
            else None
        )
        source_options = tuple(sorted((source_variable_overrides or {}).items())) if project_source else ()
        key = (
            norm_path,
            source_options,
            source_project_follow_pin,
            source_conversion_preserve_root,
            source_frame,
            bool(instanced),
            str(axis or 'preserve'),
            str(front_axis or 'preserve'),
            float(node_scale),
            load_flag,
            payload_flag,
            ms_opts,
            unify_obj_material,
        )
        if key in assets:
            return assets[key]

        cache_key = (norm_path, load_flag, ms_opts, source_options, source_frame) if (
            ms_opts is not None or source_options or source_frame is not None
        ) else (norm_path, load_flag)
        if unify_obj_material:
            cache_key = (*cache_key, 'unified-obj-material')
        if source_project_follow_pin:
            cache_key = (*cache_key, source_project_follow_pin)
        source = None
        reload_source = reload if reload_override is None else bool(reload_override)
        if reload_source:
            _SOURCE_STAGE_CACHE.pop(cache_key, None)
            _MULTI_ROOT_CACHE.pop((norm_path, load_flag), None)
        elif cache_key in _SOURCE_STAGE_CACHE:
            cached_mtime, cached_source = _SOURCE_STAGE_CACHE[cache_key]
            if cached_mtime == mtime:
                source = cached_source
            else:
                reload_source = True

        if source is None:
            source = _open_source_stage(
                path,
                reload=reload_source,
                load_payloads=load_flag,
                megascans_lod=megascans_lod,
                megascans_resolution=megascans_resolution,
                megascans_normal_convention=megascans_normal_convention,
                source_variable_overrides=dict(source_options),
                source_project_follow_pin=source_project_follow_pin,
                source_frame=source_frame,
                unify_obj_material=unify_obj_material,
            )
            if not (
                project_source
                and (globals().get('_SKIP_SIMULATION', False) or globals().get('_SKIP_HAIR_GENERATION', False))
            ):
                while len(_SOURCE_STAGE_CACHE) >= _MAX_SOURCE_STAGE_CACHE:
                    _SOURCE_STAGE_CACHE.pop(next(iter(_SOURCE_STAGE_CACHE)), None)
                _SOURCE_STAGE_CACHE[cache_key] = (mtime, source)
        keepalive.append(source)
        if ((source_project_follow_pin or source_conversion_preserve_root) and axis == 'preserve' and front_axis == 'preserve'
                and node_scale == 1.0 and load_flag and not payload_flag):
            assets[key] = source
            return source
        stage = wrap_source_stage(
            source,
            instanced=instanced,
            norm_path=norm_path,
            mtime=(mtime, source_options, source_frame) if source_options or source_frame is not None else mtime,
            axis=axis,
            front_axis=front_axis,
            node_scale=node_scale,
            load_payloads=load_flag,
            use_as_payload=payload_flag,
            preserve_scene_root=source_project_follow_pin or source_conversion_preserve_root,
        )
        assets[key] = stage
        return stage

    node_hashes = {}
    metahuman_materials = {}
    metahuman_stages = {}

    def _metahuman_materials(node):
        from metahuman import inspect_metahuman_materials
        paths = tuple(files[did] for did in (
            node.get('inputDependencyId'), node.get('metahumanBodyDependencyId')
        ) if did and did in files)
        head_bc_did = node.get('metahumanHeadBasecolorDependencyId')
        head_bc_path = files.get(head_bc_did) if head_bc_did else None
        cache_key = (paths, head_bc_path)
        if cache_key not in metahuman_materials:
            textures, mat_sig = inspect_metahuman_materials(paths)
            textures = {
                slot: {ch_k: _resolve_live_texture_path(ch_v) for ch_k, ch_v in ch.items()}
                for slot, ch in (textures or {}).items()
            }
            if head_bc_path and os.path.isfile(head_bc_path):
                textures.setdefault('head', {})['baseColor'] = _resolve_live_texture_path(head_bc_path)
                st = os.stat(head_bc_path)
                mat_sig = (mat_sig, ('head_bc_override', os.path.normcase(os.path.realpath(head_bc_path)), st.st_mtime_ns, st.st_size))
            metahuman_materials[cache_key] = (textures, mat_sig)
        return metahuman_materials[cache_key]

    def _node_cache_sig(nid):
        import json as _json
        n = lookup[nid]
        dep_stamps = _pose_dependency_stamps(n, files)
        for k_name in ('inputDependencyId', 'publishedDependencyId', 'nativeProjectDependencyId', 'metahumanBodyDependencyId', 'metahumanHeadBasecolorDependencyId', 'mdBridgeDependencyId', 'mdGarmentCacheDependencyId'):
            did = n.get(k_name)
            if did and did in files:
                p = files[did]
                np_p = os.path.normcase(os.path.realpath(p))
                if os.path.isfile(np_p):
                    ext = os.path.splitext(np_p)[1].lower()
                    mt = _sublayer_project_stamp(np_p) if ext in ('.sublayer', '.orchflow') else os.path.getmtime(np_p)
                    sz = os.path.getsize(np_p)
                    if ext == '.obj':
                        mtl_sib = os.path.splitext(np_p)[0] + '.mtl'
                        if os.path.isfile(mtl_sib):
                            dep_stamps.append((f'{did}:mtl', mtl_sib, os.path.getmtime(mtl_sib), os.path.getsize(mtl_sib)))
                else:
                    mt, sz = 0.0, -1
                dep_stamps.append((did, np_p, mt, sz))
        native_path = (n.get('nativePath') or '').strip()
        if native_path:
            np_p = os.path.normcase(os.path.realpath(native_path))
            if os.path.isfile(np_p):
                dep_stamps.append(('nativePath', np_p, os.path.getmtime(np_p), os.path.getsize(np_p)))
            else:
                dep_stamps.append(('nativePath', np_p, 0.0, -1))
        disk_cache_path = _resolve_disk_cache_path(n)
        if disk_cache_path:
            dc_p = os.path.normcase(os.path.realpath(disk_cache_path))
            if os.path.isfile(dc_p):
                dep_stamps.append(('diskCachePath', dc_p, os.path.getmtime(dc_p), os.path.getsize(dc_p)))
            else:
                dep_stamps.append(('diskCachePath', dc_p, 0.0, -1))
        if n.get('operation') == 'metahuman' and bool(n.get('metahumanMaterials', True)):
            _, material_stamp = _metahuman_materials(n)
            dep_stamps.append(('mh_mats', material_stamp))
        if n.get('operation') == 'hdri' and isinstance(n.get('hdri'), dict):
            hdri_cfg = n['hdri']
            hdri_dids = []
            if hdri_cfg.get('textureDependencyId'):
                hdri_dids.append(('hdri', hdri_cfg['textureDependencyId']))
            for idx, dome in enumerate(hdri_cfg.get('domes') or []):
                if isinstance(dome, dict) and dome.get('textureDependencyId'):
                    hdri_dids.append((f'hdri_dome_{idx}', dome['textureDependencyId']))
            for tag, did in hdri_dids:
                if did in files:
                    np_p = os.path.normcase(os.path.realpath(files[did]))
                    if os.path.isfile(np_p):
                        dep_stamps.append((tag, did, np_p, os.path.getmtime(np_p), os.path.getsize(np_p)))
                    else:
                        dep_stamps.append((tag, did, np_p, 0.0, -1))
        in_sigs = [(edge['id'], node_hashes.get(edge['source'], edge['source'])) for edge in incoming[nid]]
        extra = _material_cache_signature(graph, n)
        _UI_ONLY_NODE_KEYS = frozenset((
            'label', 'name', 'position', 'selected', 'measured',
            'width', 'height', 'dragging', 'resizing', 'zIndex',
        ))
        _op = n.get('operation')
        if _op == 'postfx':
            cache_node = {k: v for k, v in n.items() if k != 'postFx' and k not in _UI_ONLY_NODE_KEYS}
        elif _op == 'camera':
            cache_node = {k: v for k, v in n.items() if k not in ('cameraViews', 'activeCameraViewId', 'camera') and k not in _UI_ONLY_NODE_KEYS}
        else:
            cache_node = {k: v for k, v in n.items() if k not in _UI_ONLY_NODE_KEYS}
        cache_versions = _generated_stage_cache_versions((n,))
        if n.get('operation') == 'hair' and any((n.get('hair') or {}).get(key) for key in ('hairLocks', 'surfaceBindings', 'surfaceMeshPath')):
            cache_versions['hairLockFrame'] = float(frame)
        if any(len(entry) > 1 and str(entry[1]).lower().endswith('.fbx') for entry in dep_stamps):
            cache_versions['fbxImportVersion'] = 2
        if any(len(entry) > 1 and str(entry[1]).lower().endswith(('.sublayer', '.orchflow')) for entry in dep_stamps):
            cache_versions['nestedProjectVersion'] = 9
        return hashlib.sha256(_json.dumps({'n': cache_node, 'in': in_sigs, 'deps': dep_stamps, 'pg': extra, 'furBounds': nid in fur_bounds_nodes, **cache_versions}, sort_keys=True).encode('utf-8')).hexdigest()

    def author_node_materials(stage, node, inputs):
        rules = node.get('materialXRules')
        selected = None
        if rules is not None:
            key = None
            if inputs and isinstance(rules, list) and all(isinstance(rule, dict) for rule in rules):
                key = (
                    tuple((edge_id, upstream.GetRootLayer().identifier) for edge_id, upstream in inputs),
                    node.get('instanced', True),
                    json.dumps([(r.get('enabled', True), r.get('searchType'), r.get('query')) for r in rules]),
                )
                selected = _MATERIAL_SELECTION_CACHE.pop(key, None)
            if selected is None:
                selected, _ = materialx_rule_selection(stage, rules)
            if key is not None:
                if len(_MATERIAL_SELECTION_CACHE) >= _MAX_MATERIAL_SELECTION_CACHE:
                    _MATERIAL_SELECTION_CACHE.pop(next(iter(_MATERIAL_SELECTION_CACHE)))
                _MATERIAL_SELECTION_CACHE[key] = selected
            if mx_selections_out is not None:
                mx_selections_out[node['id']] = selected
        author_materialx_rules(stage, node, files, procedural_graph=graph.get('proceduralGraph'),
                               selected_override=selected)

    def _eval_node(id, node_reload=None):
        effective_reload = bool(reload) if node_reload is None else bool(node_reload)
        node = lookup[id]
        disk_cache_path = _resolve_disk_cache_path(node)
        if disk_cache_path and os.path.isfile(disk_cache_path):
            existing_layer = Sdf.Layer.Find(disk_cache_path)
            if existing_layer is not None:
                existing_layer.Reload(force=True)
            cached_stage = Usd.Stage.Open(disk_cache_path)
            if cached_stage is None:
                raise ValueError(f'Unable to open cached node stage: {disk_cache_path}')
            results[id] = cached_stage
            keepalive.append(cached_stage)
            return
        operation = node['operation']
        if operation == 'backgroundPlane':
            if incoming[id]:
                raise ValueError('Background Plane nodes do not accept incoming scenes')
            stage, _ = empty_stage()
            author_background_plane(stage, node, files)
            results[id] = stage
            return
        if operation == 'zbrush':
            inputs = [(edge['id'], results[edge['source']]) for edge in incoming[id]]
            if not inputs:
                raise ValueError('ZBrush node needs an incoming USD connection')
            if len(inputs) == 1:
                upstream = inputs[0][1]
            else:
                upstream, _ = empty_stage()
                upstream.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
                upstream.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
                for edge_id, up_s in inputs:
                    name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
                    prim = upstream.OverridePrim('/Scene/' + name)
                    prim.GetReferences().AddReference(up_s.GetRootLayer().identifier, up_s.GetDefaultPrim().GetPath())
                keepalive.extend([upstream, *[u for _, u in inputs]])
            goz_dep = node.get('zbrushGozDependencyId')
            if goz_dep and goz_dep in files and os.path.isfile(files[goz_dep]):
                stage, overlay = _apply_zbrush_goz_overlay(
                    upstream,
                    files[goz_dep],
                    node.get('zbrushPrimMap'),
                    import_uvs=bool(node.get('zbrushImportUvs', False)),
                    import_mask=bool(node.get('zbrushImportMask', False)),
                )
                results[id] = stage
                keepalive.extend([overlay, stage, upstream])
            else:
                results[id] = upstream
            return
        if operation in ('application', 'substance_painter', 'marvelous_designer') and node.get('liveAdjustment'):
            branch=dict(graph);branch['targetNodeId']=id
            branch['nodes']=[{**n,'operation':('source' if n.get('inputDependencyId') else 'output'),'liveAdjustment':None,'publication':None,'publishedDependencyId':None} if n['id']==id else n for n in graph['nodes']]
            compose=globals().get('compose_live_adjustment')
            if compose is None:
                from usd_publish import compose_live_adjustment as compose
            precompiled = None
            if not node.get('inputDependencyId') and len(incoming[id]) == 1:
                src_id = incoming[id][0]['source']
                if src_id in results:
                    precompiled = (results[src_id], list(keepalive))
            results[id],alive=compose(branch,node['liveAdjustment'],precompiled_stage=precompiled)
            keepalive.extend(alive);return
        if operation in ('application', 'substance_painter', 'marvelous_designer'):
            inputs = [(edge['id'], results[edge['source']]) for edge in incoming[id]]
            md_dep = node.get('mdBridgeDependencyId')
            cache_id = node.get('mdGarmentCacheDependencyId')
            cache_settings = node.get('mdGarmentCache')
            if (cache_id or cache_settings) and (
                operation != 'marvelous_designer' or cache_id not in files or not cache_settings
            ):
                raise ValueError('Marvelous Designer garment cache needs a linked Alembic file and target mesh')

            def finish_garment_stage(stage, garment_root=None):
                if cache_id:
                    from md_garment_cache import animate_garment, apply_garment_shading, replace_garment, wrap_garment
                    units = node.get('applicationMetersPerUnit') or 0.001
                    solidify_cfg = node.get('mdSolidify')
                    has_solidify = isinstance(solidify_cfg, dict) and float(solidify_cfg.get('thicknessMm') or 0) > 0
                    replacement_roots = []
                    if 'targetMeshPaths' in cache_settings:
                        if cache_settings.get('transferMode') == 'wrap':
                            stage, cache_layers, wrapped_paths = wrap_garment(
                                stage, files[cache_id], cache_settings, units,
                                reload=effective_reload, apply_shading=not has_solidify,
                            )
                            replacement_roots.extend(wrapped_paths)
                        else:
                            stage, cache_layers, replacement_root = replace_garment(
                                stage, files[cache_id], cache_settings, units, id,
                                reload=effective_reload, apply_shading=not has_solidify,
                            )
                            if replacement_root is not None:
                                replacement_roots.append(replacement_root)
                    else:
                        stage, cache_layers = animate_garment(
                            stage, files[cache_id], cache_settings, units, reload=effective_reload,
                        )
                    keepalive.extend(cache_layers)
                    if has_solidify:
                        from garment_solidify import solidify_garment
                        roots = [garment_root] if garment_root is not None else []
                        for replacement_root in replacement_roots:
                            if not any(replacement_root.HasPrefix(root) for root in roots):
                                roots.append(replacement_root)
                        for root in roots:
                            stage = solidify_garment(stage, solidify_cfg, root_path=root)
                            keepalive.append(stage)
                        if cache_settings.get('subdivide') or cache_settings.get('smoothNormals'):
                            stage = apply_garment_shading(stage, cache_settings, root_paths=roots)
                            keepalive.append(stage)
                results[id] = stage

            garment_stage = None
            if md_dep and md_dep in files and not (
                operation == 'marvelous_designer' and files[md_dep].lower().endswith('.abc')
            ):
                md_scale = float(node.get('applicationMetersPerUnit') or 0.001)
                garment_stage = source_stage(
                    md_dep,
                    instanced=False,
                    axis='preserve',
                    node_scale=md_scale,
                    unify_obj_material=(
                        operation == 'marvelous_designer'
                        and node.get('mdUnifyMaterial') is True
                        and os.path.splitext(files[md_dep])[1].lower() == '.obj'
                    ),
                    reload_override=effective_reload,
                )
                if operation == 'marvelous_designer' and not cache_id and node.get('mdSolidify') is not None:
                    from garment_solidify import solidify_garment

                    garment_stage = solidify_garment(garment_stage, node['mdSolidify'])
                    keepalive.append(garment_stage)
            if garment_stage is not None and len(inputs) == 1:
                upstream = inputs[0][1]
                overlay = Sdf.Layer.CreateAnonymous('md_bridge.usda')
                overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
                stage = Usd.Stage.Open(overlay)
                inherit_stage_metrics(stage, upstream)
                stage.SetStartTimeCode(min(upstream.GetStartTimeCode(), garment_stage.GetStartTimeCode()))
                stage.SetEndTimeCode(max(upstream.GetEndTimeCode(), garment_stage.GetEndTimeCode()))
                default_prim = upstream.GetDefaultPrim()
                if default_prim and default_prim.IsValid():
                    stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
                parent_path = default_prim.GetPath() if (default_prim and default_prim.IsValid()) else Sdf.Path('/Scene')
                garment_mount = UsdGeom.Xform.Define(stage, parent_path.AppendChild('MD_Garment'))
                upstream_parent = upstream.GetPrimAtPath(parent_path)
                if upstream_parent and upstream_parent.IsValid():
                    parent_xf = UsdGeom.Xformable(upstream_parent).GetLocalTransformation()
                    if parent_xf != Gf.Matrix4d(1):
                        existing_op = next(
                            (
                                op
                                for op in garment_mount.GetOrderedXformOps()
                                if op.GetOpName() == 'xformOp:transform:cancelParent'
                            ),
                            None,
                        )
                        if existing_op is not None:
                            existing_op.Set(parent_xf.GetInverse())
                        else:
                            garment_mount.AddTransformOp(opSuffix='cancelParent').Set(parent_xf.GetInverse())
                garment_prim = UsdGeom.Xform.Define(stage, garment_mount.GetPath().AppendChild('Garment')).GetPrim()
                garment_default = garment_stage.GetDefaultPrim()
                garment_target = garment_default.GetPath() if (garment_default and garment_default.IsValid()) else Sdf.Path('/Scene')
                garment_prim.GetReferences().AddReference(garment_stage.GetRootLayer().identifier, garment_target)
                keepalive.extend([overlay, stage, upstream, garment_stage])
                finish_garment_stage(stage, garment_mount.GetPath())
                return
            if garment_stage is not None:
                inputs.append((f'{id}:md_bridge', garment_stage))
            if len(inputs) == 1:
                finish_garment_stage(inputs[0][1], Sdf.Path('/Scene') if garment_stage is not None else None)
                return
            if inputs:
                stage, root = empty_stage()
                garment_root = None
                stage.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
                stage.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
                for edge_id, upstream in inputs:
                    name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
                    prim = stage.OverridePrim('/Scene/' + name)
                    if upstream is garment_stage:
                        garment_root = prim.GetPath()
                    prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, upstream.GetDefaultPrim().GetPath())
                    has_instances = stage_has_instances(upstream)
                    mark_reference_instanceable(prim, upstream, enable=node.get('instanced', True) and has_instances)
                keepalive.extend([stage, *[u for _, u in inputs]])
                finish_garment_stage(stage, garment_root)
                return
            raise ValueError(f'Application node {id} has no connected input or saved live adjustment.')
        inputs = [(edge['id'], results[edge['source']]) for edge in incoming[id]]
        if operation == 'source' and node.get('inputDependencyId'):
            instanced = node.get('instanced', True)
            load_payloads = bool(node.get('loadPayloads', True))
            use_as_payload = bool(node.get('useAsPayload', False))
            inputs.insert(
                0,
                (
                    'own-source',
                    source_stage(
                        node['inputDependencyId'],
                        instanced=instanced,
                        axis=node.get('axis', 'preserve'),
                        front_axis=node.get('frontAxis', 'preserve'),
                        node_scale=node.get('scale', 1.0),
                        load_payloads=load_payloads,
                        use_as_payload=use_as_payload,
                        megascans_lod=node.get('megascansLod', 0),
                        megascans_resolution=node.get('megascansResolution', 'auto'),
                        megascans_normal_convention=node.get('megascansNormalConvention', 'opengl'),
                        source_variable_overrides=node.get('sourceVariableOverrides'),
                        source_project_follow_pin=node.get('sourceProjectFollowPin', False),
                        source_conversion_preserve_root=bool(node.get('sourceConversionPreserveRoot') or (node.get('sourceConversion') or {}).get('followPin')),
                        source_frame=node.get('sourceFrame'),
                    ),
                ),
            )
        elif operation == 'metahuman':
            import tempfile
            from metahuman import apply_metahuman_materials, compose_dna_pair, load_dna
            head_path = files.get(node.get('inputDependencyId'))
            body_path = files.get(node.get('metahumanBodyDependencyId'))
            if not head_path and not body_path:
                raise ValueError('MetaHuman needs a linked Head or Body .dna file')
            lod = node.get('metahumanLod', 0)
            load_mats = bool(node.get('metahumanMaterials', True))
            include_eyelashes = bool(node.get('metahumanEyelashes', True))
            textures, mat_sig = _metahuman_materials(node) if load_mats else (None, None)

            def dna_stamp(path):
                if not path:
                    return None
                norm = os.path.normcase(os.path.abspath(path))
                try:
                    stat = os.stat(path)
                    return norm, stat.st_mtime_ns, stat.st_size
                except OSError:
                    return norm, None, None

            rig_key = ('metahuman-rig-v1', dna_stamp(head_path), dna_stamp(body_path), lod)
            axis = node.get('axis', 'preserve')
            front_axis = node.get('frontAxis', 'preserve')
            scale = node.get('scale', 1.0)
            key = (rig_key, mat_sig, include_eyelashes, axis, front_axis, scale)
            if key not in assets:
                rig = metahuman_stages.get(rig_key)
                if rig is None:
                    # Cache the rig alone so edited textures and material toggles
                    # can reuse the geometry and the assembled skeleton.
                    digest = hashlib.sha256(repr(rig_key).encode('utf-8')).hexdigest()[:32]
                    cache_dir = os.path.join(tempfile.gettempdir(), 'sublayer_metahuman_cache')
                    cache_path = os.path.join(cache_dir, f'node_{digest}.usdc')
                    rig = None if reload else _load_node_disk_cache(cache_path)
                    if rig is None:
                        if head_path and body_path:
                            head = load_dna(head_path, lod)
                            body = load_dna(body_path, lod)
                            rig = compose_dna_pair(head, body)
                            keepalive.extend([head, body])
                        else:
                            rig = load_dna(head_path or body_path, lod)
                        _save_node_disk_cache(cache_dir, cache_path, rig)
                    else:
                        _touch_cache_file(cache_path)
                    metahuman_stages[rig_key] = rig
                keepalive.append(rig)
                material_key = (rig_key, mat_sig, include_eyelashes)
                dna_stage = metahuman_stages.get(material_key)
                if dna_stage is None:
                    dna_stage = rig
                    if load_mats or not include_eyelashes:
                        layer = Sdf.Layer.CreateAnonymous('metahuman_materials.usda')
                        layer.subLayerPaths = [rig.GetRootLayer().identifier]
                        dna_stage = Usd.Stage.Open(layer)
                        inherit_stage_metrics(dna_stage, rig)
                        dna_stage.SetDefaultPrim(dna_stage.GetPrimAtPath(rig.GetDefaultPrim().GetPath()))
                        if not include_eyelashes:
                            from metahuman import _classify_mesh_slot
                            lash_prims = [
                                prim for prim in dna_stage.Traverse()
                                if prim.IsA(UsdGeom.Mesh) and _classify_mesh_slot(prim.GetName(), str(prim.GetPath())) == 'eyelashes'
                            ]
                            for prim in lash_prims:
                                if prim.IsValid():
                                    prim.SetActive(False)
                        if load_mats:
                            apply_metahuman_materials(dna_stage, textures_by_slot=textures)
                    metahuman_stages[material_key] = dna_stage
                keepalive.append(dna_stage)
                assets[key] = wrap_source_stage(dna_stage, instanced=False, axis=axis, front_axis=front_axis, node_scale=scale)
            inputs.insert(0, ('own-source', assets[key]))
        elif operation == 'blender':
            blend_dep = node.get('nativeProjectDependencyId')
            usd_dep = node.get('publishedDependencyId') or node.get('inputDependencyId')
            instanced = bool(node.get('instanced', False))
            blend_path = (files.get(blend_dep) if blend_dep else None) or (node.get('nativePath') or '').strip()
            gn_object = (node.get('blenderGeometryNodeObject') or '').strip()
            selections = node.get('blenderSelections')
            if gn_object:
                if not blend_path:
                    raise ValueError(f'Blender node "{node.get("label", id)}" needs a linked .blend file to run Geometry Nodes.')
                if not os.path.isfile(blend_path):
                    raise ValueError(f'Blender file does not exist: {blend_path}')
                upstream_input = None
                if len(inputs) == 1:
                    upstream_input = inputs[0][1]
                elif len(inputs) > 1:
                    upstream_input, _root = empty_stage()
                    upstream_input.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
                    upstream_input.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
                    for edge_id, upstream in inputs:
                        name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
                        prim = upstream_input.OverridePrim('/Scene/' + name)
                        prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, upstream.GetDefaultPrim().GetPath())
                        has_instances = stage_has_instances(upstream)
                        mark_reference_instanceable(prim, upstream, enable=node.get('instanced', True) and has_instances)
                    keepalive.append(upstream_input)
                material_mode = node.get('blenderMaterialMode') or 'off'
                convert_procedurals = bool(node.get('blenderConvertProcedurals', False))
                export_skeletons = bool(node.get('blenderExportSkeletons', False))
                scene_name = node.get('blenderScene') or None
                node_scale = node.get('scale', 1.0)
                est_secs = node.get('lastExtractionSeconds')
                gn_input_sig = (
                    hashlib.sha256(
                        json.dumps(
                            [(e['id'], node_hashes.get(e['source'], e['source'])) for e in incoming[id]],
                            sort_keys=True,
                        ).encode('utf-8')
                    ).hexdigest()[:32]
                    if upstream_input is not None
                    else None
                )
                gn_stage = get_or_process_blender_geometry_node_stage(
                    blend_path,
                    gn_object,
                    gn_params=node.get('blenderGeometryNodeParams'),
                    input_stage=upstream_input,
                    reload=effective_reload,
                    material_mode=material_mode,
                    est_seconds=est_secs,
                    convert_procedurals=convert_procedurals,
                    export_skeletons=export_skeletons,
                    scene_name=scene_name,
                    input_sig=gn_input_sig,
                )
                keepalive.append(gn_stage)
                wrapped = wrap_source_stage(gn_stage, instanced=instanced, node_scale=node_scale)
                inputs = [('gn-output', wrapped)]
            elif isinstance(selections, list) and len(selections) == 0:
                if not inputs:
                    stage, _ = empty_stage()
                    results[id] = stage
                    return
            elif blend_path:
                if not os.path.isfile(blend_path):
                    raise ValueError(f'Blender file does not exist: {blend_path}')
                mtime = os.path.getmtime(blend_path)
                sel_key = None if selections is None else tuple(sorted(str(x) for x in selections))
                material_mode = node.get('blenderMaterialMode') or 'off'
                convert_procedurals = bool(node.get('blenderConvertProcedurals', False))
                export_skeletons = bool(node.get('blenderExportSkeletons', False))
                scene_name = node.get('blenderScene') or None
                node_scale = node.get('scale', 1.0)
                asset_key_tuple = ('blender', os.path.normcase(os.path.abspath(blend_path)), mtime, sel_key, instanced, material_mode, convert_procedurals, export_skeletons, scene_name, float(node_scale))
                if asset_key_tuple in assets:
                    wrapped = assets[asset_key_tuple]
                else:
                    est_secs = node.get('lastExtractionSeconds')
                    b_stage = get_or_extract_blender_memory_stage(blend_path, selections, reload=effective_reload, material_mode=material_mode, est_seconds=est_secs, convert_procedurals=convert_procedurals, export_skeletons=export_skeletons, scene_name=scene_name)
                    keepalive.append(b_stage)
                    wrapped = wrap_source_stage(b_stage, instanced=instanced, node_scale=node_scale)
                    assets[asset_key_tuple] = wrapped
                inputs.insert(0, ('own-source', wrapped))
            elif usd_dep and usd_dep in files:
                inputs.insert(0, ('own-source', source_stage(usd_dep, instanced=instanced, node_scale=node.get('scale', 1.0), reload_override=effective_reload)))
            elif not inputs:
                raise ValueError(f'Blender node "{node.get("label", id)}" needs a linked .blend file.')
        elif operation not in ('source', 'blender', 'substance_painter', 'marvelous_designer', 'zbrush', 'transform', 'group', 'restructure', 'output', 'assetOverride', 'materialx', 'material_bind', 'globalskin', 'light', 'hdri', 'fog', 'postfx', 'hair', 'fur', 'cache_edit', 'camera', 'delete', 'scatter', 'instancer', 'character', 'pose', 'animation'):
            raise ValueError(f'Unsupported USD graph operation: {operation}')
        if not inputs:
            raise ValueError(f'{operation.title()} node needs a linked USD file or incoming USD connection')
        if operation == 'fog' and len(inputs) == 1:
            from fog import apply_volumes
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('fog.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_volumes(stage, node, frame)
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'animation':
            if len(inputs) != 1:
                raise ValueError("Animation needs exactly one incoming scene")
            from animation_node import apply_animation
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('animation.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            default = upstream.GetDefaultPrim()
            if default:
                stage.SetDefaultPrim(stage.GetPrimAtPath(default.GetPath()))
            apply_animation(stage, upstream, node)
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'pose' and len(inputs) == 1:
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('pose.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            keepalive.extend([upstream, overlay, stage])
            from pose_node import apply_pose
            apply_pose(stage, node, files, keepalive, reload, live_poses=live_poses)
            update_rigid_character_attachments(stage, live_grooms=live_grooms)
            update_surface_bound_hair(stage, frame, all_timecodes=True)
            results[id] = stage
            return
        if operation == 'character':
            stage, alive_char = compose_character_node(
                inputs, node, files=files, reload=reload,
                wrap_fn=wrap_source_stage, live_grooms=live_grooms, frame=frame,
            )
            if node.get('_inspectCharacterInputs'):
                for edge in incoming[id]:
                    branch = stage.GetPrimAtPath('/Scene/Branch_' + hashlib.sha256(edge['id'].encode()).hexdigest()[:16])
                    label = lookup[edge['source']].get('label')
                    if branch and label:
                        branch.SetCustomDataByKey('sublayer:characterInputLabel', str(label))
            keepalive.extend(alive_char)
            results[id] = stage
            return
        if operation == 'assetOverride':
            inputs = [(edge, override_stage(stage, node.get('assetOverrides', []), files, keepalive, override_cache)) for edge, stage in inputs]
        if operation == 'material_bind':
            stage, alive_bind = compose_material_binding_node(inputs, node)
            keepalive.extend(alive_bind)
            results[id] = stage
            return
        if operation == 'light' and len(inputs)==1:
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('light.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_light_overrides(
                stage,
                node.get('lightOverrides', []),
                spatial_scale=node.get('scale', 1.0),
                intensity_scale=node.get('lightIntensityScale', 1.0),
            )
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation in ('camera', 'postfx') and len(inputs) == 1:
            upstream = inputs[0][1]
            if operation == 'camera' and node.get('cameraOverrides'):
                overlay = Sdf.Layer.CreateAnonymous('camera-overrides.usda')
                overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
                stage = Usd.Stage.Open(overlay)
                inherit_stage_metrics(stage, upstream)
                stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
                from scene_cameras import apply_camera_overrides
                apply_camera_overrides(stage, node['cameraOverrides'])
                keepalive.extend([upstream, overlay, stage])
                results[id] = stage
            else:
                results[id] = upstream
            return
        if operation == 'globalskin' and len(inputs) == 1:
            from globalskin_node import apply_globalskin
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('globalskin.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_globalskin(stage, node.get('globalSkin'), node_id=id)
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'hdri' and len(inputs)==1:
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('hdri.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_hdri(stage, node.get('hdri'), files)
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'hair' and len(inputs) == 1:
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('hair.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_hair(
                stage,
                node.get('hair'),
                skip_deleted_paths=downstream_deleted.get(id),
                interactive_hair=(id in live_hair_nodes),
                keepalive=keepalive,
                node_id=id,
                downstream=id in downstream_hair,
                frame=frame,
            )
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'fur' and len(inputs) == 1:
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('fur.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            del_set = downstream_deleted.get(id)
            fur_cfg_eff = node.get('fur')
            if del_set and isinstance(fur_cfg_eff, dict) and isinstance(fur_cfg_eff.get('grooms'), list):
                kept_grooms = []
                for entry in fur_cfg_eff['grooms']:
                    if not isinstance(entry, dict):
                        continue
                    op_str = str(entry.get('outputPrimPath') or '').strip()
                    if not op_str or not op_str.startswith('/'):
                        safe_name = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(entry.get('name') or 'Fur'))
                        op_str = f"/Scene/{safe_name or 'Fur'}"
                    if not _is_path_deleted(op_str, del_set):
                        kept_grooms.append(entry)
                fur_cfg_eff = {**fur_cfg_eff, 'grooms': kept_grooms}
            if not globals().get('_SKIP_SIMULATION', False):
                from fur_node import apply_fur, apply_fur_bounds
                grooms_list = fur_cfg_eff.get('grooms') if isinstance(fur_cfg_eff, dict) else None
                if isinstance(grooms_list, list):
                    if len(grooms_list) > 0:
                        if id in fur_bounds_nodes and apply_fur_bounds(stage, fur_cfg_eff):
                            pass
                        else:
                            _apply_fur_per_item_cached(stage, fur_cfg_eff, files, str(node.get('id') or ''), keepalive)
                else:
                    if id not in fur_bounds_nodes or not apply_fur_bounds(stage, fur_cfg_eff):
                        apply_fur(stage, fur_cfg_eff, dep_paths=files, node_id=str(node.get('id') or ''))
            else:
                fur_cfg = fur_cfg_eff or {}
                for entry in (fur_cfg.get('grooms') or []):
                    if not isinstance(entry, dict) or not entry.get('enabled', True):
                        continue
                    if str(entry.get('mode') or 'generate').strip().lower() == 'existing':
                        continue
                    op_str = str(entry.get('outputPrimPath') or '').strip()
                    if not op_str or not op_str.startswith('/'):
                        safe_name = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(entry.get('name') or 'Fur'))
                        op_str = f"/Scene/{safe_name or 'Fur'}"
                    UsdGeom.BasisCurves.Define(stage, op_str)
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'cache_edit' and len(inputs) == 1:
            upstream = inputs[0][1]
            overlay = Sdf.Layer.CreateAnonymous('cache_edit_root.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_cache_edit(stage, node.get('cacheEdit'), skip_deleted_paths=downstream_deleted.get(id))
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'materialx' and len(inputs)==1:
            upstream=inputs[0][1]
            overlay=Sdf.Layer.CreateAnonymous('materialx.usda')
            overlay.subLayerPaths=[upstream.GetRootLayer().identifier]
            stage=Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage,upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            del_set = downstream_deleted.get(id)
            eff_node = node
            if del_set and isinstance(node.get('materialXRules'), list) and mx_selections_out is None:
                kept_rules = []
                for rule in node['materialXRules']:
                    if not isinstance(rule, dict):
                        continue
                    sel = str(rule.get('selector') or '').strip()
                    mode = str(rule.get('matchMode') or 'simple').strip().lower()
                    if mode == 'simple' and sel.startswith('/') and '*' not in sel and _is_path_deleted(sel, del_set):
                        continue
                    kept_rules.append(rule)
                eff_node = {**node, 'materialXRules': kept_rules}
            if not (isinstance(eff_node.get('materialXRules'), list) and len(eff_node['materialXRules']) == 0 and isinstance(node.get('materialXRules'), list) and len(node['materialXRules']) > 0):
                author_node_materials(stage, eff_node, inputs)
            keepalive.extend([upstream,overlay,stage])
            results[id]=stage
            return
        if operation == 'delete' and len(inputs)==1:
            upstream=inputs[0][1]
            overlay=Sdf.Layer.CreateAnonymous('delete.usda');overlay.subLayerPaths=[upstream.GetRootLayer().identifier]
            stage=Usd.Stage.Open(overlay);keepalive.extend([overlay,stage,upstream])
            inherit_stage_metrics(stage,upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_delete(stage,node.get('deletePaths',[]))
            results[id]=stage;return
        if operation=='transform' and len(inputs)==1:
            upstream=inputs[0][1]
            overlay=Sdf.Layer.CreateAnonymous('transform.usda');overlay.subLayerPaths=[upstream.GetRootLayer().identifier]
            stage=Usd.Stage.Open(overlay);inherit_stage_metrics(stage,upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            ds_pfxs = all_downstream_transform_prefixes(graph, id) if node.get('transformTargets') else None
            apply_transform(stage,node,stage.GetDefaultPrim(),live_transforms[id] if id in live_node_ids else None,downstream_prefixes=ds_pfxs,frame=frame)
            keepalive.extend([upstream,overlay,stage]);results[id]=stage;return
        if operation in ('source', 'blender', 'metahuman', 'assetOverride', 'output') and len(inputs) == 1:
            stage = inputs[0][1]
            if operation == 'source' and (node.get('sourceReplacements') or node.get('sourcePassThrough') is False):
                from source_replacements import replace_source_prims
                suppressed = (stage.GetDefaultPrim().GetPath(),) if node.get('sourcePassThrough') is False and incoming[id] else ()
                stage, layers = replace_source_prims(stage, node.get('sourceReplacements', []), suppressed)
                keepalive.extend(layers)
            results[id] = stage
            return
        if operation == 'group':
            from collections import Counter
            group_mode = str(node.get('groupMode') or 'reparent').strip().lower()
            if group_mode not in ('reparent', 'merge'):
                raise ValueError(f'Unsupported group mode: {group_mode}')
            sanitized = _sanitize_group_name(node.get('groupName'))

            if len(inputs) == 1:
                upstream = inputs[0][1]
                default_prim = upstream.GetDefaultPrim()
                target_path = default_prim.GetPath() if (default_prim and default_prim.IsValid()) else Sdf.Path('/Scene')
                if group_mode == 'merge':
                    overlay = Sdf.Layer.CreateAnonymous('group_merge.usda')
                    overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
                    stage = Usd.Stage.Open(overlay)
                    inherit_stage_metrics(stage, upstream)
                    stage.SetDefaultPrim(stage.GetPrimAtPath(target_path))
                    apply_transform(stage, node, stage.GetDefaultPrim(), None)
                    keepalive.extend([upstream, overlay, stage])
                    results[id] = stage
                    return
                stage, root = empty_stage()
                stage.SetStartTimeCode(upstream.GetStartTimeCode())
                stage.SetEndTimeCode(upstream.GetEndTimeCode())
                group_path = f'/Scene/{sanitized}'
                group_xform = UsdGeom.Xform.Define(stage, group_path)
                group_prim = group_xform.GetPrim()
                group_prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, target_path)
                if default_prim and default_prim.IsValid() and default_prim.GetTypeName() == 'SkelRoot':
                    group_prim.SetTypeName('SkelRoot')
                apply_transform(stage, node, group_prim, None)
                keepalive.extend([stage, upstream])
                results[id] = stage
                return

            def _prepare_direct_merge_layer(up_stage, up_default):
                """Return (layer, target_path) for collision-free direct referencing, or (None, None) to fall back to Branch_<hash>."""
                xformable = UsdGeom.Xformable(up_default)
                ops = xformable.GetOrderedXformOps()
                if not ops:
                    return up_stage.GetRootLayer(), up_default.GetPath()
                if any(op.GetNumTimeSamples() > 0 for op in ops):
                    return None, None
                root_mat = xformable.GetLocalTransformation(Usd.TimeCode.Default())
                if Gf.IsClose(root_mat, Gf.Matrix4d(1), 1e-9):
                    return up_stage.GetRootLayer(), up_default.GetPath()
                children = list(up_default.GetChildren())
                for child in children:
                    if child.IsA(UsdGeom.Xformable):
                        if UsdGeom.Xformable(child).GetResetXformStack():
                            return None, None
                    else:
                        # Non-Xformable child (e.g. Scope) containing Xformable descendants would lose root_mat.
                        for desc in Usd.PrimRange(child):
                            if desc != child and desc.IsA(UsdGeom.Xformable):
                                return None, None
                pushed_layer = Sdf.Layer.CreateAnonymous('group_merge_input.usda')
                pushed_layer.subLayerPaths = [up_stage.GetRootLayer().identifier]
                pushed_stage = Usd.Stage.Open(pushed_layer)
                inherit_stage_metrics(pushed_stage, up_stage)
                pushed_root = pushed_stage.GetPrimAtPath(up_default.GetPath())
                UsdGeom.Xformable(pushed_root).SetXformOpOrder([])
                for child in pushed_root.GetChildren():
                    if child.IsA(UsdGeom.Xformable):
                        prepend_root_transform(child, root_mat, 'groupMergeUnits')
                keepalive.extend([pushed_layer, pushed_stage])
                return pushed_layer, up_default.GetPath()

            stage, root = empty_stage()
            stage.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
            stage.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
            if group_mode == 'merge':
                container_path = '/Scene'
                container_prim = root.GetPrim() if hasattr(root, 'GetPrim') else root
            else:
                container_path = f'/Scene/{sanitized}'
                container_prim = UsdGeom.Xform.Define(stage, container_path).GetPrim()
            edge_src_map = {e['id']: e['source'] for e in incoming[id]}

            per_input_info = []
            name_counts = Counter()
            skel_root_count = 0
            for edge_id, upstream in inputs:
                default_prim = upstream.GetDefaultPrim()
                valid = bool(default_prim and default_prim.IsValid())
                names = {c.GetName() for c in default_prim.GetChildren()} if valid else set()
                is_skel = valid and default_prim.GetTypeName() == 'SkelRoot'
                if is_skel:
                    skel_root_count += 1
                for name in names:
                    name_counts[name] += 1
                per_input_info.append((edge_id, upstream, default_prim, valid, names, is_skel))

            colliding_names = {name for name, cnt in name_counts.items() if cnt > 1}
            for edge_id, upstream, default_prim, valid, names, is_skel in per_input_info:
                target_path = default_prim.GetPath() if valid else Sdf.Path('/Scene')
                has_collision = bool(names & colliding_names) or (is_skel and skel_root_count > 1)
                direct_layer, direct_target = (None, None)
                if valid and not has_collision:
                    direct_layer, direct_target = _prepare_direct_merge_layer(upstream, default_prim)
                if direct_layer is not None:
                    container_prim.GetReferences().AddReference(direct_layer.identifier, direct_target)
                    if is_skel and container_prim.GetTypeName() != 'SkelRoot':
                        container_prim.SetTypeName('SkelRoot')
                else:
                    child_name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
                    child_prim = stage.OverridePrim(f'{container_path}/{child_name}')
                    child_prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, target_path)
                    has_instances = stage_has_instances(upstream)
                    carries_live = edge_src_map.get(edge_id) in live_carrier_nodes
                    mark_reference_instanceable(child_prim, upstream, enable=(not carries_live) and node.get('instanced', True) and has_instances)

            apply_transform(stage, node, container_prim, None)
            keepalive.append(stage)
            keepalive.extend(u for _, u in inputs)
            results[id] = stage
            return
        if operation == 'restructure':
            if len(inputs) == 1:
                upstream = inputs[0][1]
            else:
                upstream, root = empty_stage()
                for edge_id, value in inputs:
                    prim = upstream.OverridePrim('/Scene/Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16])
                    prim.GetReferences().AddReference(value.GetRootLayer().identifier, value.GetDefaultPrim().GetPath())
                upstream.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
                upstream.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
                keepalive.append(upstream)
            overlay = Sdf.Layer.CreateAnonymous('restructure.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            default_prim = upstream.GetDefaultPrim()
            if default_prim and default_prim.IsValid():
                stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
            apply_restructure(stage, upstream, node.get('restructureRules', []))
            keepalive.extend([upstream, overlay, stage])
            keepalive.extend(u for _, u in inputs)
            results[id] = stage
            return
        if operation == 'instancer':
            if len(inputs) == 1:
                upstream = inputs[0][1]
            else:
                upstream, root = empty_stage()
                for edge_id, value in inputs:
                    prim = upstream.OverridePrim('/Scene/Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16])
                    prim.GetReferences().AddReference(value.GetRootLayer().identifier, value.GetDefaultPrim().GetPath())
                upstream.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
                upstream.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
                keepalive.append(upstream)
            overlay = Sdf.Layer.CreateAnonymous('instancer.usda')
            overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
            stage = Usd.Stage.Open(overlay)
            inherit_stage_metrics(stage, upstream)
            stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
            apply_instancer(stage, upstream, node, keepalive)
            keepalive.extend([upstream, overlay, stage])
            results[id] = stage
            return
        if operation == 'scatter':
            if not inputs:
                raise ValueError('Connect at least one upstream stage to Scatter')
            pass_through = bool((node.get('scatter') or {}).get('passThrough', False))
            if pass_through and len(inputs) == 1:
                upstream = inputs[0][1]
                overlay = Sdf.Layer.CreateAnonymous('scatter.usda')
                overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
                stage = Usd.Stage.Open(overlay)
                inherit_stage_metrics(stage, upstream)
                default_prim = upstream.GetDefaultPrim()
                if default_prim and default_prim.IsValid():
                    stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))
                keepalive.extend([overlay, stage, upstream])
            else:
                stage, root = empty_stage()
                stage.SetStartTimeCode(min(value.GetStartTimeCode() for _, value in inputs))
                stage.SetEndTimeCode(max(value.GetEndTimeCode() for _, value in inputs))
                if pass_through:
                    for edge_id, upstream in inputs:
                        name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
                        prim = stage.OverridePrim('/Scene/' + name)
                        prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, upstream.GetDefaultPrim().GetPath())
                        has_instances = stage_has_instances(upstream)
                        mark_reference_instanceable(prim, upstream, enable=node.get('instanced', True) and has_instances)
                keepalive.append(stage)
            apply_scatter(stage, node, inputs)
            results[id] = stage
            return
        stage, root = empty_stage()
        stage.SetStartTimeCode(min(value.GetStartTimeCode() for _,value in inputs));stage.SetEndTimeCode(max(value.GetEndTimeCode() for _,value in inputs))
        edge_src_map = {e['id']: e['source'] for e in incoming[id]}
        for edge_id, upstream in inputs:
            name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
            prim = stage.OverridePrim('/Scene/' + name)
            prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, upstream.GetDefaultPrim().GetPath())
            # Transform ops live on the enclosing Scene prim. Descendants remain
            # read-only instance proxies unless upstream has uninstanced prims or node disabled instancing.
            has_instances = stage_has_instances(upstream)
            carries_live = edge_src_map.get(edge_id) in live_carrier_nodes
            mark_reference_instanceable(prim, upstream, enable=(not carries_live) and operation != 'fog' and node.get('instanced', True) and has_instances)
        if operation == 'transform':
            ds_pfxs = all_downstream_transform_prefixes(graph, id) if node.get('transformTargets') else None
            apply_transform(stage,node,root,live_transforms[id] if id in live_node_ids else None,downstream_prefixes=ds_pfxs,frame=frame)
            if node.get('transformTargets'):
                update_surface_bound_hair(stage, frame, all_timecodes=True)
        if operation == 'delete':apply_delete(stage,node.get('deletePaths',[]))
        if operation == 'materialx':
            author_node_materials(stage, node, inputs)
        if operation == 'globalskin':
            from globalskin_node import apply_globalskin
            apply_globalskin(stage, node.get('globalSkin'), node_id=id)
        if operation == 'light':apply_light_overrides(stage,node.get('lightOverrides',[]),spatial_scale=node.get('scale',1.0),intensity_scale=node.get('lightIntensityScale',1.0))
        if operation == 'camera' and node.get('cameraOverrides'):
            from scene_cameras import apply_camera_overrides
            apply_camera_overrides(stage, node['cameraOverrides'])
        if operation == 'fog':
            from fog import apply_volumes
            apply_volumes(stage, node, frame)
        if operation == 'hdri':apply_hdri(stage,node.get('hdri'),files)
        if operation == 'hair':apply_hair(stage,node.get('hair'),skip_deleted_paths=downstream_deleted.get(id),interactive_hair=(id in live_hair_nodes),keepalive=keepalive,node_id=id,downstream=id in downstream_hair,frame=frame)
        if operation == 'fur':
            del_set = downstream_deleted.get(id)
            fur_cfg_eff = node.get('fur')
            if del_set and isinstance(fur_cfg_eff, dict) and isinstance(fur_cfg_eff.get('grooms'), list):
                kept_grooms = []
                for entry in fur_cfg_eff['grooms']:
                    if not isinstance(entry, dict):
                        continue
                    op_str = str(entry.get('outputPrimPath') or '').strip()
                    if not op_str or not op_str.startswith('/'):
                        safe_name = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(entry.get('name') or 'Fur'))
                        op_str = f"/Scene/{safe_name or 'Fur'}"
                    if not _is_path_deleted(op_str, del_set):
                        kept_grooms.append(entry)
                fur_cfg_eff = {**fur_cfg_eff, 'grooms': kept_grooms}
            if not globals().get('_SKIP_SIMULATION', False):
                from fur_node import apply_fur
                grooms_list = fur_cfg_eff.get('grooms') if isinstance(fur_cfg_eff, dict) else None
                if isinstance(grooms_list, list):
                    if len(grooms_list) > 0:
                        _apply_fur_per_item_cached(stage, fur_cfg_eff, files, str(node.get('id') or ''), keepalive)
                else:
                    apply_fur(stage, fur_cfg_eff, dep_paths=files, node_id=str(node.get('id') or ''))
            else:
                fur_cfg = fur_cfg_eff or {}
                for entry in (fur_cfg.get('grooms') or []):
                    if not isinstance(entry, dict) or not entry.get('enabled', True):
                        continue
                    if str(entry.get('mode') or 'generate').strip().lower() == 'existing':
                        continue
                    op_str = str(entry.get('outputPrimPath') or '').strip()
                    if not op_str or not op_str.startswith('/'):
                        safe_name = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(entry.get('name') or 'Fur'))
                        op_str = f"/Scene/{safe_name or 'Fur'}"
                    UsdGeom.BasisCurves.Define(stage, op_str)
        if operation == 'cache_edit':apply_cache_edit(stage,node.get('cacheEdit'),skip_deleted_paths=downstream_deleted.get(id))
        if operation == 'pose':
            from pose_node import apply_pose
            apply_pose(stage, node, files, keepalive, reload, live_poses=live_poses)
            update_rigid_character_attachments(stage, live_grooms=live_grooms)
            update_surface_bound_hair(stage, frame, all_timecodes=True)
        if operation == 'source' and (node.get('sourceReplacements') or node.get('sourcePassThrough') is False):
            from source_replacements import replace_source_prims
            suppressed = (
                tuple(Sdf.Path('/Scene/Branch_' + hashlib.sha256(edge['id'].encode()).hexdigest()[:16])
                      for edge in incoming[id])
                if node.get('sourcePassThrough') is False else ()
            )
            stage, layers = replace_source_prims(stage, node.get('sourceReplacements', []), suppressed)
            keepalive.extend(layers)
        results[id] = stage

    _DISK_UNSAFE_OPS = (
        'instancer', 'fog', 'fur', 'animation',
        'application', 'substance_painter', 'marvelous_designer', 'zbrush',
        'assetOverride', 'pose', 'character',
    )
    # These ops already have dedicated disk caches or are lightweight scene overlays,
    # so they skip writing a redundant node_<sig>.usdc copy, while still allowing
    # deterministic downstream nodes (such as Hair) to use the shared node disk cache.
    _DISK_SKIP_SELF_OPS = ('blender', 'metahuman', 'hdri', 'light', 'globalskin')
    node_disk_safe = {}
    node_deterministic = {}
    node_timings = {}
    active_order = [nid for nid in order if nid in needed]
    total_nodes = len(active_order)
    for step_idx, id in enumerate(active_order, start=1):
        node = lookup[id]
        op = node.get('operation')
        node_label = _node_progress_label(node)
        skip_sim_active = bool(globals().get('_SKIP_SIMULATION', False))
        skip_hair_active = bool(globals().get('_SKIP_HAIR_GENERATION', False))
        skip_any = skip_sim_active or skip_hair_active
        if op == 'hair' and skip_hair_active and len(incoming[id]) == 1:
            src_id = incoming[id][0]['source']
            if src_id in results:
                node_disk_safe[id] = False
                node_deterministic[id] = False
                node_hashes[id] = node_hashes.get(src_id, src_id)
                results[id] = results[src_id]
                continue
        fur = node.get('fur') or {}
        # A single Source supplies a stable layer and dependency stamp. Painted masks
        # and live upstream stages may change independently of the graph signature.
        can_cache_fur = (
            op != 'fur'
            or (len(incoming[id]) == 1
                and lookup[incoming[id][0]['source']].get('operation') == 'source'
                and not incoming[incoming[id][0]['source']]
                and not fur.get('textureAssignments')
                and not fur.get('_paintingActive'))
        )
        can_node_cache = (
            id not in live_carrier_nodes
            and id not in live_pose_carriers
            and id not in live_hair_nodes
            and op not in ('application', 'substance_painter', 'assetOverride')
            and not (op == 'marvelous_designer' and node.get('liveAdjustment'))
            and can_cache_fur
            and not (live_poses is not None and op == 'pose')
            and not (live_grooms is not None and op == 'character')
        )
        can_store_node_cache = can_node_cache and not skip_any
        upstream_disk_safe = all(node_disk_safe.get(e['source'], False) for e in incoming[id])
        upstream_deterministic = all(node_deterministic.get(e['source'], False) for e in incoming[id])
        is_deterministic = (
            not bounds_preview
            and can_node_cache
            and upstream_deterministic
            and op != 'animation'
            and not (op == 'cache_edit' and (node.get('cacheEdit') or {}).get('simEnabled'))
            and node.get('loadPayloads', True) is not False
            and not node.get('useAsPayload')
            and 'sourceFrame' not in node
        )
        node_deterministic[id] = is_deterministic
        node_chain_disk_safe = (
            not bounds_preview
            and can_node_cache
            and upstream_disk_safe
            and op not in _DISK_UNSAFE_OPS
            and not node.get('sourceReplacements')
            and node.get('sourcePassThrough') is not False
            and node.get('loadPayloads', True) is not False
            and not node.get('useAsPayload')
            and 'sourceFrame' not in node
        )
        can_md_disk_cache = (
            op == 'marvelous_designer'
            and not node.get('liveAdjustment')
            and bool(node.get('mdGarmentCacheDependencyId') or node.get('mdBridgeDependencyId'))
            and is_deterministic
        )
        can_node_disk_cache = (node_chain_disk_safe and op not in _DISK_SKIP_SELF_OPS) or can_md_disk_cache
        node_disk_safe[id] = node_chain_disk_safe
        node_reload = bool(reload) and (reload_nodes is None or id in reload_nodes)
        del_sig = (
            ":del:" + hashlib.sha256("\n".join(sorted(downstream_deleted[id])).encode("utf-8")).hexdigest()[:16]
            if downstream_deleted.get(id)
            else ""
        )
        sig = _node_cache_sig(id) + animation_environment_revision({"nodes": [node]}) + del_sig
        node_hashes[id] = sig
        if can_node_cache and not node_reload and sig in _NODE_RESULT_CACHE:
            c_stage, c_keep = _NODE_RESULT_CACHE.pop(sig)
            _NODE_RESULT_CACHE[sig] = (c_stage, c_keep)
            if mx_selections_out is not None and sig in _NODE_MX_SELECTIONS_CACHE:
                mx_selections_out[id] = _NODE_MX_SELECTIONS_CACHE[sig]
            results[id] = c_stage
            keepalive.extend(c_keep)
            node_timings[id] = {'ms': 0.0, 'cached': True}
            continue
        node_cache_dir, node_cache_usdc = _node_disk_cache_path(sig) if can_node_disk_cache else (None, None)
        use_node_disk_cache = bool(node_cache_usdc) and (graph_cache_paths is None or can_md_disk_cache)
        if node_reload and node_cache_usdc and os.path.isfile(node_cache_usdc):
            try:
                os.remove(node_cache_usdc)
            except Exception:
                pass
        elif not node_reload and use_node_disk_cache:
            disk_t0 = time.perf_counter()
            disk_stage = _load_node_disk_cache(node_cache_usdc)
            if disk_stage is not None:
                report_status(f"Loading cached {node_label} ({step_idx}/{total_nodes})...")
                while len(_NODE_RESULT_CACHE) >= _MAX_NODE_RESULT_CACHE:
                    _NODE_RESULT_CACHE.pop(next(iter(_NODE_RESULT_CACHE)), None)
                _NODE_RESULT_CACHE[sig] = (disk_stage, [disk_stage])
                results[id] = disk_stage
                keepalive.append(disk_stage)
                node_timings[id] = {'ms': round((time.perf_counter() - disk_t0) * 1000.0, 1), 'cached': True}
                continue
        report_status(f"Recalculating {node_label} ({step_idx}/{total_nodes})...")
        before_keep = len(keepalive)
        node_t0 = time.perf_counter()
        _eval_node(id, node_reload=node_reload)
        node_elapsed_s = time.perf_counter() - node_t0
        resolved_dc = _resolve_disk_cache_path(node)
        dc_missing = bool(resolved_dc) and not os.path.isfile(resolved_dc)
        auto_disk_cache_path = None
        if (
            node_elapsed_s > 5.0
            and not bounds_preview
            and not interactive_hair
            and not (resolved_dc and os.path.isfile(resolved_dc))
        ):
            proj_dir = str(graph.get('projectDir') or '').strip()
            if proj_dir and os.path.isdir(proj_dir):
                try:
                    import re as _re
                    import uuid as _uuid
                    cache_dir = os.path.join(proj_dir, 'cache')
                    os.makedirs(cache_dir, exist_ok=True)
                    safe_id = _re.sub(r'[^A-Za-z0-9._-]+', '_', str(id)).strip('._') or 'node'
                    cache_path = os.path.join(cache_dir, f'{safe_id}.usdc')
                    tmp_path = os.path.join(cache_dir, f'.{safe_id}.{_uuid.uuid4().hex[:8]}.tmp.usdc')
                    try:
                        flat_layer = results[id].Flatten()
                        if flat_layer.Export(tmp_path):
                            os.replace(tmp_path, cache_path)
                            auto_disk_cache_path = f'cache/{safe_id}.usdc'
                            dc_missing = False
                    finally:
                        if os.path.isfile(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass
                except Exception:
                    pass
        node_timings[id] = {
            'ms': round(node_elapsed_s * 1000.0, 1),
            'cached': False,
            **({'diskCacheMissing': True} if dc_missing else {}),
            **({'autoDiskCachePath': auto_disk_cache_path} if auto_disk_cache_path else {}),
        }
        if can_store_node_cache:
            while len(_NODE_RESULT_CACHE) >= _MAX_NODE_RESULT_CACHE:
                old_sig = next(iter(_NODE_RESULT_CACHE))
                _NODE_RESULT_CACHE.pop(old_sig, None)
                _NODE_MX_SELECTIONS_CACHE.pop(old_sig, None)
            _NODE_RESULT_CACHE[sig] = (results[id], keepalive[before_keep:])
            if mx_selections_out is not None and id in mx_selections_out:
                _NODE_MX_SELECTIONS_CACHE[sig] = mx_selections_out[id]
        if can_store_node_cache and can_node_disk_cache and use_node_disk_cache and node_elapsed_s >= _disk_cache_threshold:
            _save_node_disk_cache(node_cache_dir, node_cache_usdc, results[id])
    result = results[target]
    point_instance_count = 0
    scene_instances = 0
    point_proto_count = 0
    for prim in result.Traverse():
        if prim.IsInstance():
            scene_instances += 1
        elif prim.IsA(UsdGeom.PointInstancer):
            inst_schema = UsdGeom.PointInstancer(prim)
            indices = inst_schema.GetProtoIndicesAttr().Get()
            if indices:
                point_instance_count += len(indices)
            point_proto_count += len(inst_schema.GetPrototypesRel().GetTargets())
    stats = {'evaluatedNodes': len(results), 'uniqueSourceAssets': len(assets),
             'prototypes': len(result.GetPrototypes()) + point_proto_count,
             'instances': scene_instances + point_instance_count,
             'nodeTimings': node_timings}
    skip_any_graph = bool(globals().get('_SKIP_SIMULATION', False) or globals().get('_SKIP_HAIR_GENERATION', False))
    if not skip_any_graph and graph_cache_paths is not None and (time.perf_counter() - compile_start) >= _disk_cache_threshold:
        _save_compiled_graph_cache(graph_cache_paths[0], graph_cache_paths[1], graph_cache_paths[2], result, stats, mx_selections_out)
    return result, keepalive, stats


def _filter_min_spacing(positions, normals, min_spacing, max_count):
    import math
    import numpy as np

    if min_spacing <= 0.0 or len(positions) == 0:
        if len(positions) > max_count:
            positions = positions[:max_count]
            if normals is not None:
                normals = normals[:max_count]
        return positions, normals

    inv_cell = 1.0 / min_spacing
    min_sq = min_spacing * min_spacing
    grid = {}
    kept_idx = []
    for i, pos in enumerate(positions):
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        cx = math.floor(px * inv_cell)
        cy = math.floor(py * inv_cell)
        cz = math.floor(pz * inv_cell)
        too_close = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = grid.get((cx + dx, cy + dy, cz + dz))
                    if not bucket:
                        continue
                    for ox, oy, oz in bucket:
                        ddx = px - ox
                        ddy = py - oy
                        ddz = pz - oz
                        if ddx * ddx + ddy * ddy + ddz * ddz < min_sq:
                            too_close = True
                            break
                    if too_close:
                        break
                if too_close:
                    break
            if too_close:
                break
        if not too_close:
            grid.setdefault((cx, cy, cz), []).append((px, py, pz))
            kept_idx.append(i)
            if len(kept_idx) >= max_count:
                break

    idx_arr = np.asarray(kept_idx, dtype=np.int64)
    return positions[idx_arr], (normals[idx_arr] if normals is not None else None)


def _sample_surface_points(
    surface_stages,
    surface_prim_path,
    min_slope_deg,
    max_slope_deg,
    up_vec,
    sample_count,
    rng,
    height_min=None,
    height_max=None,
):
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom

    target_path = None
    match_name = None
    if surface_prim_path:
        if surface_prim_path.startswith('/') and Sdf.Path.IsValidPathString(surface_prim_path):
            target_path = Sdf.Path(surface_prim_path)
        else:
            match_name = surface_prim_path

    all_v0 = []
    all_v1 = []
    all_v2 = []

    for s_stage in surface_stages:
        xf_cache = UsdGeom.XformCache()
        for prim in s_stage.Traverse(Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if target_path is not None:
                p_path = prim.GetPath()
                if p_path != target_path and not p_path.HasPrefix(target_path):
                    continue
            elif match_name is not None and prim.GetName() != match_name:
                continue

            mesh = UsdGeom.Mesh(prim)
            pts_vt = mesh.GetPointsAttr().Get()
            counts_vt = mesh.GetFaceVertexCountsAttr().Get()
            indices_vt = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts_vt or not counts_vt or not indices_vt:
                continue

            pts = np.asarray(pts_vt, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[0] == 0:
                continue
            mat = np.asarray(xf_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            pts_w = pts @ mat[:3, :3] + mat[3, :3]

            counts = np.asarray(counts_vt, dtype=np.int64)
            indices = np.asarray(indices_vt, dtype=np.int64)
            if np.all(counts == 3):
                tris = indices.reshape(-1, 3)
            elif np.all(counts == 4):
                quads = indices.reshape(-1, 4)
                tris = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
            else:
                tri_list = []
                offset = 0
                for c in counts:
                    if c >= 3:
                        i0 = indices[offset]
                        for k in range(1, c - 1):
                            tri_list.append((i0, indices[offset + k], indices[offset + k + 1]))
                    offset += c
                if not tri_list:
                    continue
                tris = np.asarray(tri_list, dtype=np.int64)

            if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                tris = tris[:, [0, 2, 1]]

            all_v0.append(pts_w[tris[:, 0]])
            all_v1.append(pts_w[tris[:, 1]])
            all_v2.append(pts_w[tris[:, 2]])

    if not all_v0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    v0 = np.vstack(all_v0)
    v1 = np.vstack(all_v1)
    v2 = np.vstack(all_v2)

    e1 = v1 - v0
    e2 = v2 - v0
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    valid = area2 > 1e-12
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    v0 = v0[valid]
    v1 = v1[valid]
    v2 = v2[valid]
    area2 = area2[valid]
    normals = cross[valid] / area2[:, None]

    cos_angle = np.clip(normals @ up_vec, -1.0, 1.0)
    slope_deg = np.degrees(np.arccos(cos_angle))
    tri_mask = (slope_deg >= min_slope_deg) & (slope_deg <= max_slope_deg)

    up_idx = 2 if up_vec[2] > 0.5 else 1
    if height_min is not None:
        tri_max_h = np.maximum(np.maximum(v0[:, up_idx], v1[:, up_idx]), v2[:, up_idx])
        tri_mask &= tri_max_h >= height_min
    if height_max is not None:
        tri_min_h = np.minimum(np.minimum(v0[:, up_idx], v1[:, up_idx]), v2[:, up_idx])
        tri_mask &= tri_min_h <= height_max

    if not np.any(tri_mask):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    v0 = v0[tri_mask]
    v1 = v1[tri_mask]
    v2 = v2[tri_mask]
    normals = normals[tri_mask]
    weights = area2[tri_mask]

    cdf = np.cumsum(weights)
    cdf /= cdf[-1]
    u = rng.uniform(0.0, 1.0, size=sample_count)
    tri_idx = np.searchsorted(cdf, u, side='right')
    tri_idx = np.minimum(tri_idx, len(v0) - 1)

    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=sample_count))
    r2 = rng.uniform(0.0, 1.0, size=sample_count)
    b0 = (1.0 - r1)[:, None]
    b1 = (r1 * (1.0 - r2))[:, None]
    b2 = (r1 * r2)[:, None]

    pos = (b0 * v0[tri_idx] + b1 * v1[tri_idx] + b2 * v2[tri_idx]).astype(np.float32)
    nrm = normals[tri_idx].astype(np.float32)

    if height_min is not None or height_max is not None:
        pt_mask = np.ones(len(pos), dtype=bool)
        if height_min is not None:
            pt_mask &= pos[:, up_idx] >= height_min
        if height_max is not None:
            pt_mask &= pos[:, up_idx] <= height_max
        pos = pos[pt_mask]
        nrm = nrm[pt_mask]

    return pos, nrm


def _resolve_scatter_prototype_prim(search_inputs, prim_path_str):
    from pxr import Sdf
    try:
        sdf_path = Sdf.Path(prim_path_str)
    except Exception as exc:
        raise ValueError(f'Invalid scatter prototype prim path: {prim_path_str}') from exc
    if not sdf_path.IsAbsolutePath() or not sdf_path.IsPrimPath() or sdf_path == Sdf.Path.absoluteRootPath:
        raise ValueError(f'Scatter prototype must be an absolute prim path: {prim_path_str}')

    for _, upstream in search_inputs:
        prim = upstream.GetPrimAtPath(sdf_path)
        if prim and prim.IsValid() and prim.IsActive():
            if prim.IsInstanceProxy():
                raise ValueError(
                    f'Cannot scatter instance-proxy prim directly: {prim_path_str}. Select its containing instance instead.'
                )
            return upstream, prim

    for edge_id, upstream in search_inputs:
        branch_prefix = '/Scene/Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
        if prim_path_str == branch_prefix or prim_path_str.startswith(branch_prefix + '/'):
            default_prim = upstream.GetDefaultPrim()
            base_path = str(default_prim.GetPath()) if (default_prim and default_prim.IsValid()) else ''
            rest = prim_path_str[len(branch_prefix):]
            mapped_str = (base_path + rest) if base_path else (rest or '/')
            mapped_path = Sdf.Path(mapped_str)
            prim = upstream.GetPrimAtPath(mapped_path)
            if prim and prim.IsValid() and prim.IsActive():
                if prim.IsInstanceProxy():
                    raise ValueError(
                        f'Cannot scatter instance-proxy prim directly: {prim_path_str}. Select its containing instance instead.'
                    )
                return upstream, prim

    raise ValueError(f'Scatter prototype prim not found in input: {prim_path_str}')


def apply_scatter(stage, node, inputs):
    import math
    import numpy as np
    from pxr import Gf, Sdf, UsdGeom, Vt

    cfg = node.get('scatter') or {}
    count = max(1, min(1_000_000, int(cfg.get('count', 100))))
    seed = max(0, int(cfg.get('seed', 42)))
    distribution = cfg.get('distribution', 'random')
    area = cfg.get('areaSize') or [20.0, 0.0, 20.0]
    ax = max(0.0, float(area[0])) if len(area) > 0 else 20.0
    ay = max(0.0, float(area[1])) if len(area) > 1 else 0.0
    az = max(0.0, float(area[2])) if len(area) > 2 else 20.0
    area_offset = cfg.get('areaOffset') or [0.0, 0.0, 0.0]
    ox = float(area_offset[0]) if len(area_offset) > 0 else 0.0
    oy = float(area_offset[1]) if len(area_offset) > 1 else 0.0
    oz = float(area_offset[2]) if len(area_offset) > 2 else 0.0
    grid_jitter = max(0.0, min(1.0, float(cfg.get('gridJitter', 0.0))))
    inner_radius_ratio = max(0.0, min(1.0, float(cfg.get('innerRadiusRatio', 0.0))))
    circle_align = str(cfg.get('circleAlign') or 'none').strip()
    if circle_align not in ('none', 'outward', 'inward', 'tangent'):
        circle_align = 'none'
    circle_even_spacing = bool(cfg.get('circleEvenSpacing', False))

    scale_uniform = bool(cfg.get('scaleUniform', True))
    scale_min = max(0.01, float(cfg.get('scaleMin', 0.8)))
    scale_max = max(scale_min, float(cfg.get('scaleMax', 1.2)))
    raw_smin_vec = cfg.get('scaleMinVec') or [scale_min, scale_min, scale_min]
    raw_smax_vec = cfg.get('scaleMaxVec') or [scale_max, scale_max, scale_max]
    scale_min_vec = [max(0.01, float(raw_smin_vec[i]) if i < len(raw_smin_vec) else scale_min) for i in range(3)]
    scale_max_vec = [max(scale_min_vec[i], float(raw_smax_vec[i]) if i < len(raw_smax_vec) else scale_max) for i in range(3)]

    random_yaw = bool(cfg.get('randomYaw', True))
    raw_rot_off = cfg.get('rotationOffset') or [0.0, 0.0, 0.0]
    rot_offset = [float(raw_rot_off[i]) if i < len(raw_rot_off) else 0.0 for i in range(3)]
    rot_min_cfg = cfg.get('rotationMin')
    rot_max_cfg = cfg.get('rotationMax')

    surface_prim_path = str(cfg.get('surfacePrimPath') or '').strip()
    surface_offset = float(cfg.get('surfaceOffset', 0.0))
    align_to_normal = bool(cfg.get('alignToNormal', False))
    align_strength = max(0.0, min(1.0, float(cfg.get('alignStrength', 1.0))))
    min_slope_deg = max(0.0, min(180.0, float(cfg.get('minSlopeDeg', 0.0))))
    max_slope_deg = max(min_slope_deg, min(180.0, float(cfg.get('maxSlopeDeg', 90.0))))
    height_min = float(cfg['heightMin']) if cfg.get('heightMin') is not None else None
    height_max = float(cfg['heightMax']) if cfg.get('heightMax') is not None else None
    min_spacing = max(0.0, float(cfg.get('minSpacing', 0.0)))

    if distribution == 'surface' and not surface_prim_path and len(inputs) >= 2:
        proto_inputs = inputs[:-1]
        surface_stages = [inputs[-1][1]]
    else:
        proto_inputs = inputs
        surface_stages = [u for _, u in inputs]

    raw_prototypes = cfg.get('prototypes') or []
    instancer = UsdGeom.PointInstancer.Define(stage, '/Scene/Scatter')
    UsdGeom.Scope.Define(stage, '/Scene/Scatter/Prototypes')
    proto_paths = []
    proto_weights = []
    if raw_prototypes:
        enabled_items = [
            (str(item.get('primPath') or '').strip(), max(0.0, float(item.get('weight', 1.0))))
            for item in raw_prototypes
            if isinstance(item, dict) and item.get('enabled', True) and str(item.get('primPath') or '').strip()
        ]
        if not enabled_items:
            raise ValueError('Enable at least one prototype prim in Scatter, or clear the prototype table')
        search_inputs = proto_inputs + [item for item in inputs if item not in proto_inputs]
        for idx, (prim_path_str, weight) in enumerate(enabled_items):
            target_upstream, target_prim = _resolve_scatter_prototype_prim(search_inputs, prim_path_str)
            proto_path = Sdf.Path(f'/Scene/Scatter/Prototypes/Proto_{idx}')
            proto_prim = stage.OverridePrim(proto_path)
            proto_prim.GetReferences().AddReference(target_upstream.GetRootLayer().identifier, target_prim.GetPath())
            proto_paths.append(proto_path)
            proto_weights.append(weight)
    else:
        for idx, (_, upstream) in enumerate(proto_inputs):
            proto_path = Sdf.Path(f'/Scene/Scatter/Prototypes/Proto_{idx}')
            proto_prim = stage.OverridePrim(proto_path)
            default_prim = upstream.GetDefaultPrim()
            if default_prim and default_prim.IsValid():
                proto_prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, default_prim.GetPath())
            else:
                children = list(upstream.GetPseudoRoot().GetChildren())
                if children:
                    proto_prim.GetReferences().AddReference(upstream.GetRootLayer().identifier, children[0].GetPath())
            proto_paths.append(proto_path)
            proto_weights.append(1.0)
    # Avoid nested USD native instancing inside PointInstancer prototypes:
    # the PointInstancer already instances each Proto_i in hardware, and nested
    # instanceable children inside a PointInstancer prototype cause NVIDIA ovrtx
    # to lose material SdfPath mappings ("Unable to find original SdfPath") on reload.
    from pxr import Usd
    for pp in proto_paths:
        p_root = stage.GetPrimAtPath(pp)
        if not p_root or not p_root.IsValid():
            continue
        while True:
            nested = [p for p in Usd.PrimRange(p_root) if p.IsInstance()]
            if not nested:
                break
            for inst in nested:
                inst.SetInstanceable(False)
    instancer.CreatePrototypesRel().SetTargets(proto_paths)

    up_is_z = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_is_z else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    normals = None
    circle_dirs = None
    offset_vec = np.array([ox, oy, oz], dtype=np.float32)

    if distribution == 'surface':
        needs_oversample = min_spacing > 0.0 or height_min is not None or height_max is not None
        sample_n = min(count * 4, 250_000) if needs_oversample else count
        positions, normals = _sample_surface_points(
            surface_stages,
            surface_prim_path,
            min_slope_deg,
            max_slope_deg,
            up_vec,
            sample_n,
            rng,
            height_min=height_min,
            height_max=height_max,
        )
        if surface_offset != 0.0 and normals is not None and len(positions) > 0:
            positions = positions + normals * np.float32(surface_offset)
        if min_spacing > 0.0 and len(positions) > 0:
            positions, normals = _filter_min_spacing(positions, normals, min_spacing, count)
        elif len(positions) > count:
            positions = positions[:count]
            normals = normals[:count]
    elif distribution == 'grid':
        cols = max(1, int(math.ceil(math.sqrt(count))))
        rows = max(1, int(math.ceil(count / cols)))
        gx = np.linspace(-ax * 0.5, ax * 0.5, cols, dtype=np.float32) if cols > 1 else np.zeros(1, dtype=np.float32)
        gz = np.linspace(-az * 0.5, az * 0.5, rows, dtype=np.float32) if rows > 1 else np.zeros(1, dtype=np.float32)
        xx, zz = np.meshgrid(gx, gz)
        px = xx.ravel()[:count].copy()
        pz = zz.ravel()[:count].copy()
        if grid_jitter > 0.0:
            cell_x = (ax / float(cols - 1)) if cols > 1 else ax
            cell_z = (az / float(rows - 1)) if rows > 1 else az
            px += rng.uniform(-0.5, 0.5, size=count).astype(np.float32) * np.float32(grid_jitter * cell_x)
            pz += rng.uniform(-0.5, 0.5, size=count).astype(np.float32) * np.float32(grid_jitter * cell_z)
        py = rng.uniform(-ay * 0.5, ay * 0.5, size=count).astype(np.float32) if ay > 0 else np.zeros(count, dtype=np.float32)
        positions = np.column_stack((px, py, pz)) + offset_vec
    elif distribution == 'circle':
        sample_n = count if circle_even_spacing else (min(count * 4, 250_000) if min_spacing > 0.0 else count)
        if inner_radius_ratio >= 1.0:
            radii = np.ones(sample_n, dtype=np.float32)
        else:
            r_sq_min = inner_radius_ratio * inner_radius_ratio
            radii = np.sqrt(rng.uniform(r_sq_min, 1.0, size=sample_n)).astype(np.float32)
        if circle_even_spacing:
            angles = np.linspace(0.0, 2.0 * math.pi, sample_n, endpoint=False, dtype=np.float32)
        else:
            angles = rng.uniform(0.0, 2.0 * math.pi, size=sample_n).astype(np.float32)
        rx_semi = ax * 0.5
        rz_semi = az * 0.5
        px = radii * np.cos(angles) * rx_semi
        pz = radii * np.sin(angles) * rz_semi
        py = rng.uniform(-ay * 0.5, ay * 0.5, size=sample_n).astype(np.float32) if ay > 0 else np.zeros(sample_n, dtype=np.float32)
        positions = np.column_stack((px, py, pz)) + offset_vec
        if circle_align != 'none':
            nx_s = max(rx_semi, 1e-6)
            nz_s = max(rz_semi, 1e-6)
            if circle_align == 'outward':
                dx = nz_s * np.cos(angles)
                dz = nx_s * np.sin(angles)
            elif circle_align == 'inward':
                dx = -nz_s * np.cos(angles)
                dz = -nx_s * np.sin(angles)
            else:
                dx = -nx_s * np.sin(angles)
                dz = nz_s * np.cos(angles)
            circle_dirs = np.column_stack((dx, np.zeros(sample_n, dtype=np.float32), dz)).astype(np.float32)
        if min_spacing > 0.0:
            positions, circle_dirs = _filter_min_spacing(positions, circle_dirs, min_spacing, count)
    else:
        sample_n = min(count * 4, 250_000) if min_spacing > 0.0 else count
        px = rng.uniform(-ax * 0.5, ax * 0.5, size=sample_n).astype(np.float32)
        py = rng.uniform(-ay * 0.5, ay * 0.5, size=sample_n).astype(np.float32) if ay > 0 else np.zeros(sample_n, dtype=np.float32)
        pz = rng.uniform(-az * 0.5, az * 0.5, size=sample_n).astype(np.float32)
        positions = np.column_stack((px, py, pz)) + offset_vec
        if min_spacing > 0.0:
            positions, _ = _filter_min_spacing(positions, None, min_spacing, count)

    actual_count = len(positions)
    if actual_count > 0:
        w_arr = np.asarray(proto_weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if len(proto_paths) > 1 and w_sum > 0.0 and not np.allclose(w_arr, w_arr[0]):
            proto_indices = rng.choice(len(proto_paths), size=actual_count, p=(w_arr / w_sum)).astype(np.int32)
        else:
            proto_indices = rng.integers(0, len(proto_paths), size=actual_count, dtype=np.int32)
    else:
        proto_indices = np.zeros(0, dtype=np.int32)

    if actual_count > 0:
        if scale_uniform:
            uniform_scales = rng.uniform(scale_min, scale_max, size=actual_count).astype(np.float32)
            scales = np.column_stack((uniform_scales, uniform_scales, uniform_scales))
        else:
            sx = rng.uniform(scale_min_vec[0], scale_max_vec[0], size=actual_count).astype(np.float32)
            sy = rng.uniform(scale_min_vec[1], scale_max_vec[1], size=actual_count).astype(np.float32)
            sz = rng.uniform(scale_min_vec[2], scale_max_vec[2], size=actual_count).astype(np.float32)
            scales = np.column_stack((sx, sy, sz))
    else:
        scales = np.zeros((0, 3), dtype=np.float32)

    if rot_min_cfg is None and rot_max_cfg is None:
        if random_yaw:
            rot_min = [0.0, 0.0, 0.0]
            rot_max = [0.0, 0.0, 360.0] if up_is_z else [0.0, 360.0, 0.0]
        else:
            rot_min = [0.0, 0.0, 0.0]
            rot_max = [0.0, 0.0, 0.0]
    else:
        rmin_src = rot_min_cfg if rot_min_cfg is not None else [0.0, 0.0, 0.0]
        rmax_src = rot_max_cfg if rot_max_cfg is not None else rmin_src
        rot_min = [float(rmin_src[i]) if i < len(rmin_src) else 0.0 for i in range(3)]
        rot_max = [max(rot_min[i], float(rmax_src[i]) if i < len(rmax_src) else rot_min[i]) for i in range(3)]

    if actual_count > 0:
        def _sample_axis_rad(axis_i):
            lo, hi = rot_min[axis_i], rot_max[axis_i]
            deg = rng.uniform(lo, hi, size=actual_count) if hi > lo else np.full(actual_count, lo, dtype=np.float64)
            return np.radians(deg + rot_offset[axis_i])

        rx = _sample_axis_rad(0)
        ry = _sample_axis_rad(1)
        rz = _sample_axis_rad(2)

        cx, sx_r = np.cos(rx * 0.5), np.sin(rx * 0.5)
        cy, sy_r = np.cos(ry * 0.5), np.sin(ry * 0.5)
        cz, sz_r = np.cos(rz * 0.5), np.sin(rz * 0.5)

        # Euler XYZ quaternion: q_local = q_z * q_y * q_x
        qw_l = cx * cy * cz + sx_r * sy_r * sz_r
        qx_l = sx_r * cy * cz - cx * sy_r * sz_r
        qy_l = cx * sy_r * cz + sx_r * cy * sz_r
        qz_l = cx * cy * sz_r - sx_r * sy_r * cz

        if align_to_normal and align_strength > 0.0 and normals is not None:
            n64 = normals.astype(np.float64)
            dots = np.clip(n64 @ up_vec, -1.0, 1.0)
            angles = np.arccos(dots) * align_strength
            axes = np.cross(up_vec, n64)
            axis_len = np.linalg.norm(axes, axis=1)
            unit_axes = np.zeros_like(axes)
            nonzero = axis_len > 1e-8
            unit_axes[nonzero] = axes[nonzero] / axis_len[nonzero, None]
            anti = (~nonzero) & (dots < 0.0)
            if np.any(anti):
                unit_axes[anti, 0] = 1.0
            half_a = angles * 0.5
            sin_a = np.sin(half_a)
            qw_a = np.cos(half_a)
            qx_a = unit_axes[:, 0] * sin_a
            qy_a = unit_axes[:, 1] * sin_a
            qz_a = unit_axes[:, 2] * sin_a

            # Hamilton product q_align * q_local
            qx = (qw_a * qx_l + qx_a * qw_l + qy_a * qz_l - qz_a * qy_l).astype(np.float32)
            qy = (qw_a * qy_l - qx_a * qz_l + qy_a * qw_l + qz_a * qx_l).astype(np.float32)
            qz = (qw_a * qz_l + qx_a * qy_l - qy_a * qx_l + qz_a * qw_l).astype(np.float32)
            qw = (qw_a * qw_l - qx_a * qx_l - qy_a * qy_l - qz_a * qz_l).astype(np.float32)
        elif circle_dirs is not None:
            arc_yaw = np.arctan2(circle_dirs[:, 0].astype(np.float64), circle_dirs[:, 2].astype(np.float64))
            half_arc = arc_yaw * 0.5
            qw_a = np.cos(half_arc)
            sin_arc = np.sin(half_arc)
            zeros_a = np.zeros(actual_count, dtype=np.float64)
            qx_a, qy_a, qz_a = (zeros_a, zeros_a, sin_arc) if up_is_z else (zeros_a, sin_arc, zeros_a)

            # Hamilton product q_arc * q_local
            qx = (qw_a * qx_l + qx_a * qw_l + qy_a * qz_l - qz_a * qy_l).astype(np.float32)
            qy = (qw_a * qy_l - qx_a * qz_l + qy_a * qw_l + qz_a * qx_l).astype(np.float32)
            qz = (qw_a * qz_l + qx_a * qy_l - qy_a * qx_l + qz_a * qw_l).astype(np.float32)
            qw = (qw_a * qw_l - qx_a * qx_l - qy_a * qy_l - qz_a * qz_l).astype(np.float32)
        else:
            qx = qx_l.astype(np.float32)
            qy = qy_l.astype(np.float32)
            qz = qz_l.astype(np.float32)
            qw = qw_l.astype(np.float32)
    else:
        qx = np.zeros(0, dtype=np.float32)
        qy = np.zeros(0, dtype=np.float32)
        qz = np.zeros(0, dtype=np.float32)
        qw = np.zeros(0, dtype=np.float32)

    # Gf.Quath memory layout for FromNumpy is (imag_x, imag_y, imag_z, real_w).
    orientations_np = np.column_stack((qx, qy, qz, qw)).astype(np.float16) if actual_count > 0 else np.zeros((0, 4), dtype=np.float16)

    instancer.CreateProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(proto_indices))
    instancer.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
    instancer.CreateScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales))
    if hasattr(Vt.QuathArray, 'FromNumpy'):
        try:
            instancer.CreateOrientationsAttr().Set(Vt.QuathArray.FromNumpy(orientations_np))
        except Exception:
            instancer.CreateOrientationsAttr().Set(Vt.QuathArray([Gf.Quath(float(w), float(x), float(y), float(z)) for x, y, z, w in zip(qx, qy, qz, qw)]))
    else:
        instancer.CreateOrientationsAttr().Set(Vt.QuathArray([Gf.Quath(float(w), float(x), float(y), float(z)) for x, y, z, w in zip(qx, qy, qz, qw)]))

    # Per-instance primvars (OpenUSD PointInstancer vertex interpolation = per-instance)
    scatter_random = rng.uniform(0.0, 1.0, size=actual_count).astype(np.float32) if actual_count > 0 else np.zeros(0, dtype=np.float32)
    pv_api = UsdGeom.PrimvarsAPI(instancer.GetPrim())
    pv_api.CreatePrimvar('scatterRandom', Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
        Vt.FloatArray.FromNumpy(scatter_random)
    )

    color_var_enabled = bool(cfg.get('colorVariationEnabled', False))
    if color_var_enabled:
        colors_np = _compute_scatter_colors(rng, actual_count, scatter_random, cfg)
        pv_api.CreatePrimvar('displayColor', Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec3fArray.FromNumpy(colors_np)
        )
        if bool(cfg.get('colorApplyToMaterials', True)):
            _inject_scatter_display_color_tint(stage, proto_paths)


def _compute_scatter_colors(rng, actual_count, scatter_random, cfg):
    import colorsys
    import numpy as np

    if actual_count <= 0:
        return np.zeros((0, 3), dtype=np.float32)

    mode = str(cfg.get('colorVariationMode') or 'hsv').strip()
    if mode == 'ramp':
        raw_a = cfg.get('colorRampA') or [0.85, 0.95, 0.75]
        raw_b = cfg.get('colorRampB') or [0.95, 0.75, 0.55]
        a = np.array([float(raw_a[i]) if i < len(raw_a) else 1.0 for i in range(3)], dtype=np.float32)
        b = np.array([float(raw_b[i]) if i < len(raw_b) else 1.0 for i in range(3)], dtype=np.float32)
        t = scatter_random[:, None]
        return np.clip((1.0 - t) * a[None, :] + t * b[None, :], 0.0, 1.0).astype(np.float32)

    raw_base = cfg.get('colorTintBase') or [1.0, 1.0, 1.0]
    br = max(0.0, min(1.0, float(raw_base[0]) if len(raw_base) > 0 else 1.0))
    bg = max(0.0, min(1.0, float(raw_base[1]) if len(raw_base) > 1 else 1.0))
    bb = max(0.0, min(1.0, float(raw_base[2]) if len(raw_base) > 2 else 1.0))
    h0, s0, v0 = colorsys.rgb_to_hsv(br, bg, bb)

    hue_j = max(0.0, min(180.0, float(cfg.get('colorHueJitter', 15.0)))) / 360.0
    sat_j = max(0.0, min(1.0, float(cfg.get('colorSatJitter', 0.15))))
    val_j = max(0.0, min(1.0, float(cfg.get('colorValJitter', 0.15))))

    h = (h0 + (rng.uniform(-hue_j, hue_j, size=actual_count) if hue_j > 0.0 else 0.0)) % 1.0
    s = np.clip(s0 + (rng.uniform(-sat_j, sat_j, size=actual_count) if sat_j > 0.0 else 0.0), 0.0, 1.0)
    v = np.clip(v0 + (rng.uniform(-val_j, val_j, size=actual_count) if val_j > 0.0 else 0.0), 0.0, 1.0)

    h6 = h * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)

    r = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [v, q, p, p, t, v], default=v)
    g = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [t, v, v, q, p, p], default=v)
    b = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [p, p, t, v, v, q], default=v)
    return np.clip(np.column_stack((r, g, b)), 0.0, 1.0).astype(np.float32)


def _inject_scatter_display_color_tint(stage, proto_paths):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    bound_by_mat = {}
    ancestor_bound_mats = set()
    scatter_prefix = Sdf.Path('/Scene/Scatter')
    for proto_path in proto_paths:
        proto_prim = stage.GetPrimAtPath(proto_path)
        if not proto_prim or not proto_prim.IsValid():
            continue
        for prim in Usd.PrimRange(proto_prim, Usd.TraverseInstanceProxies()):
            if not (prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset) or prim == proto_prim):
                continue
            api = UsdShade.MaterialBindingAPI(prim)
            bind_target = prim
            while bind_target and bind_target.IsInstanceProxy():
                bind_target = bind_target.GetParent()
            if not bind_target or not bind_target.IsValid():
                continue
            for purpose in ('', 'full', 'preview'):
                mat, rel = api.ComputeBoundMaterial(materialPurpose=purpose)
                if mat and mat.GetPrim().IsValid():
                    mat_path = mat.GetPath()
                    if mat.GetPrim().IsInstanceProxy():
                        continue
                    if rel and rel.IsValid() and scatter_prefix.HasPrefix(rel.GetPrim().GetPath()):
                        ancestor_bound_mats.add(mat_path)
                    bound_by_mat.setdefault(mat_path, []).append((bind_target, purpose))

    if not bound_by_mat:
        return

    materials_scope_defined = False
    for idx, (orig_mat_path, bindings) in enumerate(bound_by_mat.items()):
        if orig_mat_path.HasPrefix(scatter_prefix) or orig_mat_path in ancestor_bound_mats:
            target_mat_prim = stage.GetPrimAtPath(orig_mat_path)
        else:
            if not materials_scope_defined:
                UsdGeom.Scope.Define(stage, '/Scene/Scatter/Materials')
                materials_scope_defined = True
            cloned_path = Sdf.Path(f'/Scene/Scatter/Materials/TintMat_{idx}')
            target_mat = UsdShade.Material.Define(stage, cloned_path)
            target_mat_prim = target_mat.GetPrim()
            target_mat_prim.GetReferences().AddInternalReference(orig_mat_path)
            seen_binds = set()
            for prim, purpose in bindings:
                key = (str(prim.GetPath()), purpose)
                if key in seen_binds:
                    continue
                seen_binds.add(key)
                bind_api = UsdShade.MaterialBindingAPI.Apply(prim)
                if purpose:
                    bind_api.Bind(target_mat, UsdShade.Tokens.strongerThanDescendants, materialPurpose=purpose)
                else:
                    bind_api.Bind(target_mat, UsdShade.Tokens.strongerThanDescendants)

        if not target_mat_prim or not target_mat_prim.IsValid():
            continue

        mat_path = target_mat_prim.GetPath()
        for child in list(target_mat_prim.GetChildren()):
            if not child.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(child)
            sid = str(sh.GetIdAttr().Get() or '')
            if sid == 'ND_standard_surface_surfaceshader' or 'standard_surface' in sid:
                reader_path = mat_path.AppendChild('ScatterDisplayColor')
                reader = UsdShade.Shader.Define(stage, reader_path)
                reader.CreateIdAttr('ND_geompropvalue_color3')
                reader.CreateInput('geomprop', Sdf.ValueTypeNames.String).Set('displayColor')
                reader.CreateInput('default', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
                reader_out = reader.CreateOutput('out', Sdf.ValueTypeNames.Color3f)

                mul_path = mat_path.AppendChild('ScatterTintMul')
                mul = UsdShade.Shader.Define(stage, mul_path)
                mul.CreateIdAttr('ND_multiply_color3')
                mul_out = mul.CreateOutput('out', Sdf.ValueTypeNames.Color3f)

                base_in = sh.GetInput('base_color') or sh.CreateInput('base_color', Sdf.ValueTypeNames.Color3f)
                if base_in.HasConnectedSource():
                    src_api, src_name, _src_type = base_in.GetConnectedSource()
                    mul.CreateInput('in1', Sdf.ValueTypeNames.Color3f).ConnectToSource(src_api, src_name)
                else:
                    val = base_in.Get()
                    base_rgb = Gf.Vec3f(float(val[0]), float(val[1]), float(val[2])) if val is not None else Gf.Vec3f(0.8, 0.8, 0.8)
                    mul.CreateInput('in1', Sdf.ValueTypeNames.Color3f).Set(base_rgb)
                mul.CreateInput('in2', Sdf.ValueTypeNames.Color3f).ConnectToSource(reader_out)
                base_in.ConnectToSource(mul_out)
            elif sid == 'UsdPreviewSurface':
                diff_in = sh.GetInput('diffuseColor') or sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
                if not diff_in.HasConnectedSource():
                    pv_path = mat_path.AppendChild('ScatterPreviewDisplayColor')
                    pv = UsdShade.Shader.Define(stage, pv_path)
                    pv.CreateIdAttr('UsdPrimvarReader_float3')
                    pv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
                    pv.CreateInput('fallback', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(1.0, 1.0, 1.0))
                    pv_out = pv.CreateOutput('result', Sdf.ValueTypeNames.Float3)
                    diff_in.ConnectToSource(pv_out)


def normalize_handoff_selection(selection):
    from pxr import Sdf
    if selection is None:return None
    if not isinstance(selection,list) or not selection or len(selection)>1000:raise ValueError('Select between 1 and 1000 handoff object roots')
    paths=[]
    for value in selection:
        if not isinstance(value,str):raise ValueError('Handoff selection must contain prim paths')
        path=Sdf.Path(value)
        if not path.IsAbsolutePath() or not path.IsPrimPath() or path==Sdf.Path.absoluteRootPath:raise ValueError('Handoff selection needs absolute object paths, not the scene pseudo-root')
        paths.append(path)
    roots=[]
    for path in sorted(set(paths),key=lambda p:(str(p).count('/'),str(p))):
        if not any(path.HasPrefix(parent) for parent in roots):roots.append(path)
    return [str(path) for path in roots]


def resolve_handoff_selection(stage, selection):
    """Evaluate saved wildcard rules while keeping exported roots concrete."""
    import fnmatch
    import re

    if selection is None:
        return None
    if not isinstance(selection, list) or not 1 <= len(selection) <= 1000:
        raise ValueError('Select between 1 and 1000 handoff object roots or patterns')
    paths, patterns = set(), {}
    for value in selection:
        if not isinstance(value, str):
            raise ValueError('Handoff selection must contain prim paths or wildcard patterns')
        if '*' in value or '?' in value:
            if len(value) > 512 or any(char.isspace() for char in value):
                raise ValueError('Invalid handoff wildcard pattern')
            patterns[value] = re.compile(fnmatch.translate(value.casefold()))
        else:
            paths.update(normalize_handoff_selection([value]))
    if patterns:
        unmatched = set(patterns)
        for count, prim in enumerate(stage.Traverse()):
            if count >= 100000:
                raise ValueError('Handoff wildcard matching exceeds the 100,000-prim budget')
            path = str(prim.GetPath())
            folded_path = path.casefold()
            name = prim.GetName().casefold()
            for rule, pattern in patterns.items():
                if pattern.fullmatch(folded_path) or pattern.fullmatch(name):
                    paths.add(path)
                    unmatched.discard(rule)
            if len(paths) > 1000:
                raise ValueError('Handoff selection matches more than 1,000 roots; narrow the patterns')
        if unmatched:
            raise ValueError('Handoff pattern matched no selectable prims: ' + ', '.join(sorted(unmatched)))
    return normalize_handoff_selection(list(paths))


def selected_handoff_input(upstream,selection):
    """Prune export-only composition; keep namespaces, ancestors and required
    material/rig/connection targets. The live graph and upstream stay intact."""
    from pxr import Sdf,Usd,UsdGeom,UsdShade
    roots=set()
    for p in normalize_handoff_selection(selection):
        path = Sdf.Path(p)
        prim = upstream.GetPrimAtPath(path)
        if (not prim or not prim.IsActive()) and p.startswith('/Handoff/'):
            remapped = Sdf.Path('/Scene/' + p[len('/Handoff/'):])
            rprim = upstream.GetPrimAtPath(remapped)
            if rprim and rprim.IsActive():
                path, prim = remapped, rprim
        if not prim or not prim.IsActive():raise ValueError('Handoff object no longer exists: '+str(path))
        if prim.IsInstanceProxy():raise ValueError('Select the containing instance root instead of its proxy child: '+str(path))
        roots.add(path)
    all_prims=list(upstream.Traverse(Usd.TraverseInstanceProxies()))
    if len(all_prims)>100000:raise ValueError('Handoff selection exceeds the 100,000-prim dependency budget')
    inspected=set()
    def covered(path):return any(path.HasPrefix(root) for root in roots)
    def dependency(path):
        prim=upstream.GetPrimAtPath(path.GetPrimPath())
        if not prim:return
        while prim.IsInstanceProxy():prim=prim.GetParent()
        target=prim.GetPath()
        if not covered(target):roots.add(target)
    while True:
        pending=[p for p in all_prims if covered(p.GetPath()) and p.GetPath() not in inspected]
        if not pending:break
        for prim in pending:
            inspected.add(prim.GetPath())
            if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset):
                api=UsdShade.MaterialBindingAPI(prim)
                for purpose in ('','preview','full'):
                    material,_=api.ComputeBoundMaterial(purpose)
                    if material:dependency(material.GetPath())
            for relation in prim.GetRelationships():
                name=relation.GetName()
                if name.startswith(('material:binding','collection:')):continue
                for target in relation.GetForwardedTargets():dependency(target)
            for attr in prim.GetAttributes():
                for target in attr.GetConnections():dependency(target)
            # Rig bindings may be authored on the selected object's ancestors.
            parent=prim.GetParent()
            while parent and not parent.IsPseudoRoot():
                for relation in parent.GetRelationships():
                    if relation.GetName().startswith('skel:'):
                        for target in relation.GetForwardedTargets():dependency(target)
                parent=parent.GetParent()
    layer=Sdf.Layer.CreateAnonymous('selected-handoff.usda');layer.subLayerPaths=[upstream.GetRootLayer().identifier]
    result=Usd.Stage.Open(layer);inherit_stage_metrics(result,upstream)
    result.SetDefaultPrim(result.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
    def retained(path):return any(path.HasPrefix(root) or root.HasPrefix(path) for root in roots)
    for prim in upstream.Traverse():
        path=prim.GetPath()
        if not retained(path) and (prim.GetParent().IsPseudoRoot() or retained(path.GetParentPath())):
            result.OverridePrim(path).SetActive(False)
    return result,[upstream,layer,result]


def coordinate_preflight(request, include_stage=False, precompiled_stage=None):
    """Prospective conversion only: never imports, exports or binds a native file."""
    from pxr import Gf, Usd, UsdGeom, UsdUtils
    import math
    axis = request.get('upAxis')
    unit, scale = request.get('metersPerUnit'), request.get('scale', 1)
    if axis not in ('Y', 'Z') or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in (unit, scale)):
        raise ValueError('Choose an explicit application up-axis and positive finite units/scale')
    factor = scale / unit
    if not math.isfinite(factor) or factor <= 1e-100 or factor >= 1e100:
        raise ValueError('Application conversion factor is outside the supported numeric range')
    graph = request.get('graph')
    if not isinstance(graph, dict) or any(n.get('id') == graph.get('targetNodeId') and n.get('operation') in ('application', 'substance_painter', 'marvelous_designer') for n in graph.get('nodes', [])):
        raise ValueError('Coordinate preparation requires the application INPUT graph, not its publication')
    if precompiled_stage is not None:
        stage, alive = precompiled_stage[0], list(precompiled_stage[1])
        stats = {}
    else:
        stage, alive, stats = compile_graph(graph, reload=bool(request.get('reload', True)))
    selection_rules=request.get('selection')
    selection=resolve_handoff_selection(stage,selection_rules)
    if selection is not None:
        stage,selected_alive=selected_handoff_input(stage,selection);alive.extend(selected_alive)
    rotation = Gf.Matrix4d(1)
    if axis == 'Z':
        rotation.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
    forward = Gf.Matrix4d().SetScale(factor) * rotation
    inverse = forward.GetInverse()
    handoff = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(handoff, '/Handoff')
    handoff.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(handoff, axis)
    UsdGeom.SetStageMetersPerUnit(handoff, unit)
    handoff.SetTimeCodesPerSecond(stage.GetTimeCodesPerSecond());handoff.SetFramesPerSecond(stage.GetFramesPerSecond());handoff.SetStartTimeCode(stage.GetStartTimeCode());handoff.SetEndTimeCode(stage.GetEndTimeCode())
    root.GetPrim().GetReferences().AddReference(stage.GetRootLayer().identifier,stage.GetDefaultPrim().GetPath())
    prepend_root_transform(root.GetPrim(),forward,'handoffCoordinates')
    # Metadata revisions cover external layers and their referenced assets. They
    # are preflight fingerprints, not content hashes or a live filesystem watcher.
    input_revision=graph_input_revision(graph,alive)
    def bounds(value):
        extent = UsdGeom.BBoxCache(Usd.TimeCode(value.GetStartTimeCode()), ['default', 'render']).ComputeWorldBound(value.GetPseudoRoot()).ComputeAlignedRange()
        return [0, 0, 0] if extent.IsEmpty() else list(extent.GetSize())
    report = {'selection':selection,'draft': {'version':1, 'app':request.get('app', ''), 'upAxis':axis,
            'metersPerUnit':unit, 'scale':scale, 'factor':factor,
            'forward':[list(row) for row in forward], 'inverse':[list(row) for row in inverse],
            'graphRevision':graph_digest(graph), 'inputRevision':input_revision,
            'usdVersion':'.'.join(map(str, Usd.GetVersion()))},
            'inputDimensions':bounds(stage) if request.get('measure',True) else [], 'handoffDimensions':bounds(handoff) if request.get('measure',True) else [], 'graphStats':stats,
            'note':'Draft only. No native project was created or imported. Return inverse applies only if the exporter retains the complete handoff convention.'}

    if selection_rules and any('*' in rule or '?' in rule for rule in selection_rules):
        report['selectionRules'] = selection_rules
    return (report, handoff, [*alive, stage, handoff]) if include_stage else report


def write_single_file_snapshot(stage, destination, replacing=False):
    """Explicit snapshot write only. Keep texture links; bake USD composition
    into one file using upstream flattening, which preserves scene instancing."""
    from pxr import Sdf,Usd,UsdGeom
    import pathlib,tempfile
    destination=pathlib.Path(destination)
    extension=destination.suffix.lower()
    if extension not in ('.usd','.usdc','.usda'):
        raise ValueError('Choose a .usd or .usdc binary snapshot, or .usda text snapshot')
    binary=extension in ('.usd','.usdc')
    def stamp():
        if not destination.exists():return None
        value=destination.stat();return (value.st_size,value.st_mtime_ns,value.st_ino)
    before=stamp()
    flattened=stage.Flatten(False)
    if not flattened:raise ValueError('Unable to compose single-file USD snapshot')
    flattened.customLayerData={**dict(stage.GetRootLayer().customLayerData),**dict(flattened.customLayerData),'orchflowSingleFile':True}
    # OpenUSD 25.08 includes an empty asset path for internal prototype references.
    if any(flattened.GetCompositionAssetDependencies()):
        raise ValueError('Single-file snapshot still has external USD composition dependencies')
    # Explicit temporary encoding overrides USD_DEFAULT_FILE_FORMAT, including
    # when the public destination uses the encoding-neutral .usd extension.
    handle,temporary=tempfile.mkstemp(prefix='.orchflow-snapshot-',suffix=('.usdc' if binary else '.usda'),dir=destination.parent)
    os.close(handle);temporary=pathlib.Path(temporary)
    installed=False
    try:
        if not flattened.Export(str(temporary)):raise ValueError('Single-file USD export failed')
        reopened=Usd.Stage.Open(str(temporary))
        if not reopened or not reopened.GetDefaultPrim() or reopened.GetDefaultPrim().GetPath()!=stage.GetDefaultPrim().GetPath():raise ValueError('Single-file USD could not be reopened with its original default prim')
        if binary and reopened.GetRootLayer().GetFileFormat().formatId!='usdc':raise ValueError('Snapshot was not written in binary USD format')
        if any(layer!=reopened.GetRootLayer() and layer!=reopened.GetSessionLayer() for layer in reopened.GetUsedLayers()):raise ValueError('Single-file USD still requires supporting USD layers')
        if UsdGeom.GetStageUpAxis(reopened)!=UsdGeom.GetStageUpAxis(stage) or UsdGeom.GetStageMetersPerUnit(reopened)!=UsdGeom.GetStageMetersPerUnit(stage):raise ValueError('Snapshot changed stage coordinate metadata')
        # Release file-backed layers before replacement on Windows.
        reopened=None
        if replacing:
            if destination.is_symlink() or stamp()!=before:raise ValueError('Handoff changed during export; existing file was preserved')
            os.replace(temporary,destination)
        else:
            import shutil
            try:
                with destination.open('xb') as target:
                    installed=True
                    with temporary.open('rb') as source:shutil.copyfileobj(source,target,1024*1024)
            except Exception:
                if installed:destination.unlink()
                raise
    finally:
        if temporary.exists():temporary.unlink()


def _goz_pack_block(tag, count, payload):
    import struct
    return struct.pack('<IIQ', tag, 16 + len(payload), count) + payload


def _apply_zbrush_goz_overlay(upstream, goz_path, prim_map=None, *, import_uvs=False, import_mask=False):
    """Apply sculpted GoZ subtools over the live upstream USD stage in an anonymous layer."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    norm_goz = os.path.normcase(os.path.realpath(goz_path))
    try:
        st_goz = os.stat(norm_goz)
        goz_key = (norm_goz, st_goz.st_mtime_ns, st_goz.st_size)
    except OSError:
        goz_key = None
    meshes = _GOZ_PARSE_CACHE.get(goz_key) if goz_key is not None else None
    if meshes is None:
        meshes = _parse_goz_file(goz_path)
        if goz_key is not None:
            if len(_GOZ_PARSE_CACHE) >= 16:
                _GOZ_PARSE_CACHE.pop(next(iter(_GOZ_PARSE_CACHE)), None)
            _GOZ_PARSE_CACHE[goz_key] = meshes
    overlay = Sdf.Layer.CreateAnonymous('zbrush_goz.usda')
    overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
    stage = Usd.Stage.Open(overlay)
    inherit_stage_metrics(stage, upstream)
    default_prim = upstream.GetDefaultPrim()
    if default_prim and default_prim.IsValid():
        stage.SetDefaultPrim(stage.GetPrimAtPath(default_prim.GetPath()))

    sample_tc = Usd.TimeCode(stage.GetStartTimeCode())
    xform_cache = UsdGeom.XformCache(sample_tc)
    pmap = prim_map if isinstance(prim_map, dict) else {}

    # Build name -> prim fallback map for meshes in upstream
    name_to_prim = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsActive() and prim.IsA(UsdGeom.Mesh) and not prim.IsInstanceProxy():
            name_to_prim.setdefault(prim.GetName(), prim)
            name_to_prim.setdefault(prim.GetName().lower(), prim)

    import re

    pmap_lower = {k.lower(): v for k, v in pmap.items()}
    pmap_base = {}
    for k, v in pmap.items():
        pmap_base.setdefault(re.sub(r'_\d+$', '', k).lower(), v)
    name_base_to_prim = {}
    for k, v in name_to_prim.items():
        name_base_to_prim.setdefault(re.sub(r'_\d+$', '', k).lower(), v)
    pmap_values = list(pmap.values())
    for gm_idx, gm in enumerate(meshes):
        raw_name = str(gm.get('name') or 'Mesh')
        base_name = re.sub(r'_\d+$', '', raw_name)
        target_path = (
            pmap.get(raw_name)
            or pmap_lower.get(raw_name.lower())
            or pmap.get(base_name)
            or pmap_lower.get(base_name.lower())
            or pmap_base.get(base_name.lower())
        )
        target_prim = stage.GetPrimAtPath(target_path) if target_path else None
        if not target_prim or not target_prim.IsValid() or not target_prim.IsA(UsdGeom.Mesh):
            target_prim = (
                name_to_prim.get(raw_name)
                or name_to_prim.get(raw_name.lower())
                or name_to_prim.get(base_name)
                or name_to_prim.get(base_name.lower())
                or name_base_to_prim.get(base_name.lower())
            )
        if (not target_prim or not target_prim.IsValid()) and len(pmap_values) == len(meshes):
            tp = stage.GetPrimAtPath(pmap_values[gm_idx])
            if tp and tp.IsValid() and tp.IsA(UsdGeom.Mesh):
                target_prim = tp
        if (not target_prim or not target_prim.IsValid()) and len(meshes) == 1 and len(pmap_values) == 1:
            tp = stage.GetPrimAtPath(pmap_values[0])
            if tp and tp.IsValid() and tp.IsA(UsdGeom.Mesh):
                target_prim = tp
        if not target_prim or not target_prim.IsValid() or target_prim.IsInstanceProxy():
            print(f'[zbrush] Warning: GoZ subtool "{raw_name}" did not match any upstream USD mesh prim', file=sys.stderr)
            continue

        mesh = UsdGeom.Mesh(target_prim)
        world_mat = xform_cache.GetLocalToWorldTransform(target_prim)
        inv_world = world_mat.GetInverse()
        verts = gm.get('points') or gm.get('vertices') or []
        if not verts:
            continue
        # Vectorized ZBrush -> local USD transform (Y/Z negated from GoZ space)
        v_np = np.asarray(verts, dtype=np.float64)
        v_goz = np.empty_like(v_np)
        v_goz[:, 0] = v_np[:, 0]
        v_goz[:, 1] = -v_np[:, 1]
        v_goz[:, 2] = -v_np[:, 2]
        m_inv = np.asarray(inv_world, dtype=np.float64)
        local_np = (v_goz @ m_inv[:3, :3] + m_inv[3, :3]).astype(np.float32)
        local_pts = Vt.Vec3fArray.FromNumpy(local_np)
        orig_pts = mesh.GetPointsAttr().Get(sample_tc) or mesh.GetPointsAttr().Get()
        moved_verts = 0
        max_delta = 0.0
        if orig_pts is not None and len(orig_pts) == len(local_pts):
            orig_np = np.asarray(orig_pts, dtype=np.float32)
            dists = np.linalg.norm(local_np - orig_np, axis=1)
            moved_verts = int(np.count_nonzero(dists > 1e-4))
            max_delta = float(dists.max()) if len(dists) else 0.0
        print(
            f'[zbrush] Applied "{raw_name}" -> {target_prim.GetPath()} '
            f'({len(local_pts)} verts, {moved_verts} moved, max_delta={max_delta:.4f})',
            file=sys.stderr,
        )
        mesh.CreatePointsAttr().Set(local_pts)

        # If topology changed, also update faceVertexCounts and faceVertexIndices
        faces = gm.get('faces') or []
        if orig_pts is None or len(local_pts) != len(orig_pts):
            fvc = []
            fvi = []
            for face in faces:
                valid = [int(i) for i in face if i >= 0]
                if len(valid) >= 3:
                    fvc.append(len(valid))
                    fvi.extend(valid)
            if fvc:
                mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray(fvc))
                mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray(fvi))

        ext = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
        if ext:
            mesh.CreateExtentAttr().Set(ext)

        pv_api = UsdGeom.PrimvarsAPI(target_prim)
        if import_uvs:
            uvs = gm.get('uvs') or []
            if uvs and faces and len(uvs) == len(faces):
                st_vals = []
                for f_idx, face in enumerate(faces):
                    f_uvs = uvs[f_idx]
                    for c_i, v_idx in enumerate(face):
                        if v_idx >= 0 and c_i < len(f_uvs):
                            u, v = f_uvs[c_i]
                            st_vals.append(Gf.Vec2f(float(u), 1.0 - float(v)))
                if st_vals:
                    st_pv = pv_api.CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
                    st_pv.Set(Vt.Vec2fArray(st_vals))

        if import_mask:
            masks = gm.get('mask') or gm.get('masks') or []
            if masks and len(masks) == len(local_pts):
                m_pv = pv_api.CreatePrimvar('zbrush_mask', Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex)
                m_pv.Set(Vt.FloatArray([float(m) for m in masks]))

    return stage, overlay


def export_zbrush_goz(request):
    """Export connected upstream meshes to a binary .goz file for ZBrush."""
    import re, struct, time, uuid
    from pxr import Gf, Usd, UsdGeom

    graph = request['graph']
    stage, alive, _ = compile_graph(graph, reload=bool(request.get('reload', False)))
    selection = request.get('selection')
    selected_prefixes = None
    if selection:
        selected_prefixes = [
            ('/Scene/' + p[len('/Handoff/'):] if p.startswith('/Handoff/') else p).rstrip('/')
            for p in selection
            if isinstance(p, str) and p.strip()
        ]

    base_name = str(request.get('baseName') or 'Sublayer_ZBrush').strip()
    slug = re.sub(r'[^A-Za-z0-9_\-]+', '_', base_name).strip('_') or 'Sublayer_ZBrush'
    local_app_data = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    bridge_dir = os.path.join(local_app_data, 'Sublayer', 'zbrush_bridge')
    os.makedirs(bridge_dir, exist_ok=True)
    dest_req = str(request.get('destination') or '').strip()
    goz_path = os.path.abspath(dest_req) if dest_req else os.path.join(bridge_dir, f'{slug}.goz')

    sample_tc = Usd.TimeCode(stage.GetStartTimeCode())
    xform_cache = UsdGeom.XformCache(sample_tc)
    goz_header = b'GoZb 1.0 ZBrush...............\x00\x00'[:32]
    buf = bytearray(goz_header)
    prim_map = {}
    used_names = set()
    mesh_count = 0
    subtool_entries = []

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsActive() or not prim.IsA(UsdGeom.Mesh):
            continue
        prim_path = str(prim.GetPath())
        if selected_prefixes is not None and not any(
            prim_path == pref or prim_path.startswith(pref + '/') for pref in selected_prefixes
        ):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get(sample_tc) or mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get(sample_tc) or mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get(sample_tc) or mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not indices:
            continue

        f_buf = bytearray()
        face_corners = []
        cursor = 0
        for c in counts:
            c_int = int(c)
            poly = [int(indices[cursor + k]) for k in range(c_int)]
            poly_corners = [cursor + k for k in range(c_int)]
            cursor += c_int
            if c_int == 3:
                f_buf.extend(struct.pack('<4i', poly[0], poly[1], poly[2], -1))
                face_corners.append((poly_corners[0], poly_corners[1], poly_corners[2], -1))
            elif c_int == 4:
                f_buf.extend(struct.pack('<4i', poly[0], poly[1], poly[2], poly[3]))
                face_corners.append((poly_corners[0], poly_corners[1], poly_corners[2], poly_corners[3]))
            elif c_int > 4:
                for k in range(1, c_int - 1):
                    f_buf.extend(struct.pack('<4i', poly[0], poly[k], poly[k + 1], -1))
                    face_corners.append((poly_corners[0], poly_corners[k], poly_corners[k + 1], -1))
        n_faces = len(face_corners)
        if n_faces == 0:
            continue

        base_sub = re.sub(r'[^A-Za-z0-9_\-]+', '_', prim.GetName()).strip('_') or 'Mesh'
        sub_name = base_sub
        suffix = 1
        while sub_name in used_names:
            sub_name = f'{base_sub}_{suffix}'
            suffix += 1
        used_names.add(sub_name)
        prim_map[sub_name] = prim_path

        world_mat = xform_cache.GetLocalToWorldTransform(prim)
        sub_blocks = bytearray()
        sub_blocks.extend(_goz_pack_block(1, 1, f'GoZMesh_{sub_name}'.encode('utf-8') + b'\x00'))

        v_buf = bytearray()
        for p in pts:
            wp = world_mat.Transform(Gf.Vec3d(p))
            v_buf.extend(struct.pack('<3f', float(wp[0]), float(-wp[1]), float(-wp[2])))
        sub_blocks.extend(_goz_pack_block(10001, len(pts), bytes(v_buf)))
        sub_blocks.extend(_goz_pack_block(20001, n_faces, bytes(f_buf)))

        pv_api = UsdGeom.PrimvarsAPI(prim)
        st_pv = pv_api.GetPrimvar('st')
        if st_pv and st_pv.HasValue():
            st_vals = st_pv.ComputeFlattened(sample_tc) or st_pv.ComputeFlattened()
            interp = st_pv.GetInterpolation()
            if st_vals and len(st_vals) > 0:
                uv_buf = bytearray()
                for c0, c1, c2, c3 in face_corners:
                    for ci in (c0, c1, c2, c3):
                        if ci < 0:
                            uv_buf.extend(struct.pack('<2f', 0.0, 0.0))
                        else:
                            vi = int(indices[ci]) if interp == UsdGeom.Tokens.vertex else ci
                            if 0 <= vi < len(st_vals):
                                u, v = float(st_vals[vi][0]), float(st_vals[vi][1])
                                uv_buf.extend(struct.pack('<2f', u, 1.0 - v))
                            else:
                                uv_buf.extend(struct.pack('<2f', 0.0, 0.0))
                sub_blocks.extend(_goz_pack_block(25001, n_faces, bytes(uv_buf)))

        buf.extend(sub_blocks)
        subtool_entries.append((sub_name, prim_path, bytes(sub_blocks)))
        mesh_count += 1

    if mesh_count == 0:
        raise ValueError('No active polygon meshes found to export to ZBrush GoZ')

    end_block = _goz_pack_block(0, 0, b'')
    buf.extend(end_block)

    def _write_goz_atomic(target_path, payload_bytes):
        tmp_p = f'{target_path}.{uuid.uuid4().hex}.tmp.goz'
        try:
            with open(tmp_p, 'wb') as out:
                out.write(payload_bytes)
            os.replace(tmp_p, target_path)
        finally:
            if os.path.exists(tmp_p):
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass

    _write_goz_atomic(goz_path, buf)

    subtool_files = []
    if mesh_count == 1:
        sub_name, prim_path, _ = subtool_entries[0]
        subtool_files.append({'name': sub_name, 'primPath': prim_path, 'path': goz_path})
    else:
        for sub_name, prim_path, sub_blocks in subtool_entries:
            sub_path = os.path.join(bridge_dir, f'{slug}__{sub_name}.goz')
            _write_goz_atomic(sub_path, goz_header + sub_blocks + end_block)
            subtool_files.append({'name': sub_name, 'primPath': prim_path, 'path': sub_path})

    return {
        'gozPath': goz_path,
        'bridgeDir': bridge_dir,
        'meshCount': mesh_count,
        'primMap': prim_map,
        'subtoolFiles': subtool_files,
        'exportedAt': int(time.time() * 1000),
    }


def export_handoff(request, prepared=None, tag_identity=True):
    """Explicit single-file handoff snapshot; never write original USD/assets."""
    from pxr import Sdf,Usd
    import pathlib,uuid
    destination=pathlib.Path(request.get('destination',''))
    if not destination.is_absolute() or destination.suffix.lower() not in ('.usd','.usdc','.usda'):
        raise ValueError('Choose an absolute .usd or .usdc binary destination, or .usda text destination')
    replacement_revisions = []
    for path in sorted(set(request.get('quickstartTargets', []))):
        try:
            stat = os.stat(path)
            replacement_revisions.append({'path':path,'size':stat.st_size,'modifiedNs':str(stat.st_mtime_ns)})
        except OSError:
            replacement_revisions.append({'path':path,'size':None,'modifiedNs':None})
    if destination.is_symlink():raise ValueError('Cannot replace a symlink handoff')
    replacing=destination.exists()
    if replacing:
        if not request.get('overwrite'):raise ValueError('Handoff destination already exists; explicit replacement is required')
        existing=Sdf.Layer.FindOrOpen(str(destination))
        handoff_prim=existing.GetPrimAtPath('/Handoff') if existing else None
        if not existing or not (existing.customLayerData.get('orchflowHandoff') or (handoff_prim and 'userProperties:orchflowRoundTripId' in handoff_prim.properties)):
            raise ValueError('Only an Sublayer-generated handoff can be replaced; source files are protected')
    if not destination.parent.is_dir():raise ValueError('Handoff parent directory does not exist')
    report,stage,alive=prepared if prepared is not None else coordinate_preflight(request,include_stage=True)
    for value in alive:
        if isinstance(value,Usd.Stage):
            for source_layer in value.GetUsedLayers():
                if source_layer.realPath and os.path.normcase(os.path.realpath(source_layer.realPath))==os.path.normcase(os.path.realpath(destination)):
                    raise ValueError('Handoff destination is an upstream USD input; choose another filename')
    root=stage.GetRootLayer();root.customLayerData={**root.customLayerData,'orchflowHandoff':True,'orchflowNamespaceVersion':2,'orchflowHandoffSelection':json.dumps(report.get('selection'))}
    round_trip=uuid.uuid4().hex
    if tag_identity:
        stage.GetDefaultPrim().CreateAttribute('userProperties:orchflowRoundTripId',Sdf.ValueTypeNames.String,custom=True).Set(round_trip)
        for prim in list(stage.Traverse()):
            if prim.IsInstanceProxy():continue
            prim.CreateAttribute('userProperties:orchflowId',Sdf.ValueTypeNames.String,custom=True).Set(hashlib.sha256((round_trip+str(prim.GetPath())).encode()).hexdigest())
    if str(request.get('app', '')).lower() == 'substance painter':
        from pxr import UsdGeom
        sample_tc = Usd.TimeCode(stage.GetStartTimeCode())
        for prim in list(stage.Traverse()):
            if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Mesh):
                continue
            for attr_name in ('points', 'faceVertexCounts', 'faceVertexIndices', 'normals', 'primvars:st', 'extent'):
                attr = prim.GetAttribute(attr_name)
                if attr and attr.GetNumTimeSamples() > 0 and attr.Get(Usd.TimeCode.Default()) is None:
                    val = attr.Get(sample_tc)
                    if val is not None:
                        attr.Set(val, Usd.TimeCode.Default())
    staged = pathlib.Path(request['stagedDestination']) if request.get('stagedDestination') else destination
    if staged != destination and (staged.parent != destination.parent or staged.exists() or staged.is_symlink()):
        raise ValueError('Invalid staged handoff destination')
    write_single_file_snapshot(stage,staged,replacing if staged == destination else False)
    return {**report,'policy':request.get('policy'),'path':str(destination),'layerPaths':[],'fileSizeBytes':staged.stat().st_size,'replacementRevisions':replacement_revisions}


def materialx_settings(settings,files):
    import math,re
    defaults={
        'name':'OrchFlowMaterial',
        'baseColor':[.7,.35,.15],'metalness':0.0,'roughness':.4,'specular':.5,'opacity':1.0,
        'baseWeight':1.0,'specularColor':[1.0,1.0,1.0],'specularIor':1.5,
        'transmission':0.0,'transmissionColor':[1.0,1.0,1.0],
        'emission':0.0,'emissionColor':[1.0,1.0,1.0],
        'coat':0.0,'coatRoughness':0.1,'coatColor':[1.0,1.0,1.0],
        'sheen':0.0,'sheenRoughness':0.3,'sheenColor':[1.0,1.0,1.0],
        'subsurface':0.0,'subsurfaceColor':[1.0,1.0,1.0],'subsurfaceScale':1.0,'subsurfaceRadius':[1.0,1.0,1.0],
        'bindingTargets':['*'],
        'baseColorTextureDependencyId':None,
        'roughnessTextureDependencyId':None,
        'metallicTextureDependencyId':None,
        'emissionTextureDependencyId':None,
        'normalTextureDependencyId':None,
        'bumpTextureDependencyId':None,
        'opacityTextureDependencyId':None,
        'transmissionTextureDependencyId':None,
        'proceduralBaseColor':None,
        'proceduralRoughness':None,
    }
    clean_settings={k:v for k,v in (settings or {}).items() if v is not None}
    value={**defaults,**clean_settings}
    if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]{0,99}',value['name']):raise ValueError('MaterialX name must be a USD identifier')
    color_defaults={
        'baseColor':[.7,.35,.15],
        'specularColor':[1.0,1.0,1.0],
        'transmissionColor':[1.0,1.0,1.0],
        'emissionColor':[1.0,1.0,1.0],
        'coatColor':[1.0,1.0,1.0],
        'sheenColor':[1.0,1.0,1.0],
        'subsurfaceColor':[1.0,1.0,1.0],
    }
    for color_key,default_c in color_defaults.items():
        c=value.get(color_key)
        if c is None:
            value[color_key]=default_c
            c=default_c
        if not isinstance(c,list) or len(c)!=3:raise ValueError(f'MaterialX {color_key} requires three channels')
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in c):
            raise ValueError(f'MaterialX {color_key} channels must be finite values between 0 and 1')
    for float_key in ['metalness','roughness','specular','opacity','baseWeight','transmission','emission','coat','coatRoughness','sheen','sheenRoughness','subsurface']:
        val=value.get(float_key)
        if val is not None and (isinstance(val,bool) or not isinstance(val,(int,float)) or not math.isfinite(val) or val<0 or (float_key!='emission' and val>1)):
            raise ValueError(f'MaterialX parameter {float_key} must be a finite value between 0 and 1')
    scale=value.get('subsurfaceScale')
    if scale is None:
        value['subsurfaceScale'] = 1.0
        scale = 1.0
    radius=value.get('subsurfaceRadius')
    if radius is None:
        value['subsurfaceRadius'] = [1.0, 1.0, 1.0]
        radius = [1.0, 1.0, 1.0]
    if isinstance(scale,bool) or not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<0:
        raise ValueError('Subsurface scale must be finite and non-negative')
    if not isinstance(radius,list) or len(radius)!=3 or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in radius):
        raise ValueError('Subsurface radius requires three finite non-negative values')
    ior=value.get('specularIor')
    if ior is not None and (isinstance(ior,bool) or not isinstance(ior,(int,float)) or not math.isfinite(ior) or ior<1):
        raise ValueError('MaterialX specular IOR must be >= 1.0')
    for key in ['baseColorTextureDependencyId','roughnessTextureDependencyId','metallicTextureDependencyId','emissionTextureDependencyId','normalTextureDependencyId','bumpTextureDependencyId','opacityTextureDependencyId','transmissionTextureDependencyId']:
        if value.get(key) and value[key] not in files:raise ValueError('MaterialX texture dependency is missing from the registry: '+str(value[key]))
    if not isinstance(value['bindingTargets'],list) or not value['bindingTargets'] or len(value['bindingTargets'])>100000 or any(not isinstance(p,str) or not p for p in value['bindingTargets']):raise ValueError('Choose explicit MaterialX binding targets or *')
    return value


def generate_procedural_mdl(sub_id, color_proc=None, rough_proc=None, base_c=(0.7, 0.35, 0.15), roughness=0.4, metalness=0.0, specular_ior=1.5, coat=0.0, opacity=1.0):
    lines = [
        "mdl 1.6;",
        "",
        "import ::materialx::noise::*;",
        "import ::state::*;",
        "import ::math::*;",
        "import ::UsdPreviewSurface::*;",
        "",
        f"export material {sub_id}(",
        f"    float3 diffuseColor = float3({base_c[0]:.4f}, {base_c[1]:.4f}, {base_c[2]:.4f}),",
        f"    float metallic = {metalness:.4f},",
        f"    float roughness = {roughness:.4f},",
        f"    uniform float ior = {specular_ior:.4f},",
        f"    float clearcoat = {coat:.4f},",
        f"    float opacity = {opacity:.4f}",
        ") = let {",
        "    float3 coord = ::state::texture_coordinate(0);",
        "    float2 uv = float2(coord.x, coord.y);",
        "    float3 obj_p = ::state::transform_point(::state::coordinate_internal, ::state::coordinate_object, ::state::position());",
    ]

    # Color modulation
    if color_proc:
        ptype = color_proc.get('type', 'noise2d')
        space = color_proc.get('space', 'uv')
        scale = color_proc.get('scale', [1.0, 1.0])
        sx = scale[0] if isinstance(scale, (list, tuple)) else scale
        sy = scale[1] if isinstance(scale, (list, tuple)) and len(scale) > 1 else sx
        amp = float(color_proc.get('amplitude', 1.0))
        octaves = int(color_proc.get('octaves', 3))

        if ptype == 'noise2d':
            lines.append(f"    float2 p_col = uv * float2({sx}, {sy});")
            lines.append(f"    float3 n_col = ::materialx::noise::mx_perlin_noise_float3(p_col) * {amp};")
        elif ptype == 'noise3d':
            lines.append(f"    float3 p_col = obj_p * {sx};")
            lines.append(f"    float3 n_col = ::materialx::noise::mx_perlin_noise_float3(p_col) * {amp};")
        elif ptype == 'fractal3d':
            pos_src = f"obj_p * {sx}" if space == 'object' else f"float3(uv.x * {sx}, uv.y * {sy}, 0.0)"
            lines.append(f"    float3 p_col = {pos_src};")
            lines.append(f"    float3 n_col = ::materialx::noise::mx_fractal_noise_float3(p_col, {octaves}, 2.0, 0.5) * {amp};")
        elif ptype == 'worley2d':
            lines.append(f"    float2 p_col = uv * float2({sx}, {sy});")
            lines.append(f"    float3 n_col = ::materialx::noise::mx_worley_noise_float3(p_col, 1.0, 0) * {amp};")
        lines.append("    float3 final_diffuse = diffuseColor * math::abs(n_col);")
    else:
        lines.append("    float3 final_diffuse = diffuseColor;")

    # Roughness modulation
    if rough_proc:
        ptype = rough_proc.get('type', 'fractal3d')
        space = rough_proc.get('space', 'object')
        scale = rough_proc.get('scale', [1.0, 1.0])
        sx = scale[0] if isinstance(scale, (list, tuple)) else scale
        sy = scale[1] if isinstance(scale, (list, tuple)) and len(scale) > 1 else sx
        amp = float(rough_proc.get('amplitude', 0.5))
        octaves = int(rough_proc.get('octaves', 3))

        if ptype == 'noise2d':
            lines.append(f"    float2 p_rg = uv * float2({sx}, {sy});")
            lines.append(f"    float n_rg = ::materialx::noise::mx_perlin_noise_float(p_rg) * {amp};")
        elif ptype == 'fractal3d':
            pos_src = f"obj_p * {sx}" if space == 'object' else f"float3(uv.x * {sx}, uv.y * {sy}, 0.0)"
            lines.append(f"    float3 p_rg = {pos_src};")
            lines.append(f"    float n_rg = ::materialx::noise::mx_fractal_noise_float(p_rg, {octaves}, 2.0, 0.5) * {amp};")
        lines.append("    float final_roughness = math::clamp(roughness + n_rg, 0.001, 1.0);")
    else:
        lines.append("    float final_roughness = roughness;")

    lines.extend([
        "} in ::UsdPreviewSurface::UsdPreviewSurface(",
        "    diffuseColor: final_diffuse,",
        "    metallic: metallic,",
        "    roughness: final_roughness,",
        "    ior: ior,",
        "    clearcoat: clearcoat,",
        "    opacity: opacity",
        ");",
        ""
    ])
    return "\n".join(lines)


def _material_cache_signature(graph, node):
    pg = graph.get('proceduralGraph')
    if node.get('operation') != 'materialx':
        return None
    compiler = _procedural_mtlx()
    rules = node.get('materialXRules')
    rule_ids = [None] if rules is None else [
        r.get('id') for r in rules if r.get('enabled', True) and r.get('mode') != 'override'
    ]
    files = {item['id']: item['path'] for item in graph.get('dependencies', [])}
    signatures = [compiler.subgraph_value_signature(compiler.bind_texture_files(
        compiler.collect_rule_subgraph(pg, node['id'], rule_id), files)) for rule_id in rule_ids]
    materials = [node.get('materialX')] if rules is None else [rule.get('material') for rule in rules]
    textures = [_material_texture_paths(material or {}, files) for material in materials]
    return [signatures, textures] if any(signatures) or any(textures) else None


_SEEN_LIVE_TEXTURE_STAMPS = {}


def _resolve_live_texture_path(path):
    """Key preview texture paths by (path, mtime_ns, size) under %TEMP% so Omniverse RTX's
    path-keyed GPU/disk cache never serves stale pixels after an in-place file overwrite
    (even across Sublayer restarts). Original user asset folders and project JSON stay untouched.
    """
    if not path or not isinstance(path, str):
        return path
    try:
        st = os.stat(path)
    except OSError:
        return path
    norm = os.path.normcase(os.path.realpath(path))
    stamp = (st.st_mtime_ns, st.st_size)
    cached = _SEEN_LIVE_TEXTURE_STAMPS.get(norm)
    if cached is not None and cached[0] == stamp and os.path.isfile(cached[1]):
        return cached[1]
    import shutil
    import tempfile
    digest = hashlib.sha256(f"{norm}:{stamp[0]}:{stamp[1]}".encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "sublayer_tex_reload", digest)
    dst = os.path.join(cache_dir, os.path.basename(path))
    if not os.path.isfile(dst):
        os.makedirs(cache_dir, exist_ok=True)
        try:
            os.link(path, dst)
        except OSError:
            shutil.copy2(path, dst)
    _SEEN_LIVE_TEXTURE_STAMPS[norm] = (stamp, dst)
    return dst


def _image_is_rgba(path):
    """Return True if path is a 4-channel (RGBA) image file."""
    if not path or not isinstance(path, str) or not os.path.isfile(path):
        return False
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.mode in ('RGBA', 'LA', 'PA')
    except Exception:
        return False


def _material_texture_paths(material, files):
    resolve = _procedural_mtlx().texture_udim_path
    return {key: resolve(files[value]) for key, value in material.items()
            if key.endswith('TextureDependencyId') and isinstance(value, str) and value in files}


def _linked_project_paths(graph):
    files = {d['id']: d['path'] for d in graph.get('dependencies', [])}
    return {n['id']: files[n['inputDependencyId']] for n in graph.get('nodes', [])
            if n.get('operation') == 'source' and n.get('inputDependencyId') in files
            and (files[n['inputDependencyId']].lower().endswith(('.sublayer', '.orchflow'))
                 or (n.get('sourceProjectFollowPin', False) and files[n['inputDependencyId']].lower().endswith('.json')))}


@lru_cache(maxsize=128)
def _linked_project_frame_scope(path, mtime_ns, size, follow_pin=False):
    graph = _load_sublayer_project_graph(path, follow_pin=follow_pin)
    compiler = _procedural_mtlx()
    scene_nodes, needed = compiler.scene_graph_scope(graph)
    uses_frame = compiler.uses_current_frame(graph, scene_nodes, needed)
    children = tuple((path, scene_nodes[node].get('sourceProjectFollowPin', False))
                     for node, path in _linked_project_paths(graph).items() if node in needed)
    return uses_frame, children, graph.get('globalValues', {})


def _linked_project_uses_frame(path, visiting, follow_pin=False):
    canonical = os.path.normcase(os.path.realpath(path))
    if canonical in visiting:
        return False
    try:
        stat = os.stat(canonical)
        uses_frame, children, _ = _linked_project_frame_scope(canonical, stat.st_mtime_ns, stat.st_size, follow_pin)
    except (OSError, ValueError, KeyError, TypeError):
        # Normal source evaluation reports missing or invalid projects.
        return False
    return uses_frame or any(_linked_project_uses_frame(child, visiting | {canonical}, target)
                             for child, target in children)


def resolve_scene_parameters(graph, frame=0.0):
    if not graph:
        return graph
    links = _linked_project_paths(graph)
    if not links and not graph.get('proceduralGraph'):
        return graph
    compiler = _procedural_mtlx()
    if links:
        nodes, needed = compiler.scene_graph_scope(graph)
        dynamic = {node_id for node_id in links.keys() & needed
                   if 'sourceFrame' not in nodes[node_id] and _linked_project_uses_frame(
                       links[node_id], set(), nodes[node_id].get('sourceProjectFollowPin', False))}
        if dynamic:
            graph = {**graph, 'nodes': [{**n, 'sourceFrame': float(frame)} if n['id'] in dynamic else n
                                       for n in graph['nodes']]}
    def source_defaults(node_id):
        path = links.get(node_id)
        if not path:
            return {}
        canonical = os.path.normcase(os.path.realpath(path))
        try:
            stat = os.stat(canonical)
            return _linked_project_frame_scope(canonical, stat.st_mtime_ns, stat.st_size)[2]
        except (OSError, ValueError, KeyError, TypeError):
            return {}

    return compiler.resolve_scene_parameters(graph, frame, source_defaults)


def _procedural_mtlx():
    try:
        import procedural_mtlx
        return procedural_mtlx
    except ModuleNotFoundError:
        import sys
        return sys.modules[__name__]


def _canonical_texture_path_for_hash(path):
    if not isinstance(path, str) or not path:
        return ''
    if '<UDIM>' in path:
        d, f = os.path.split(path)
        return os.path.join(os.path.normcase(os.path.abspath(d)) if d else '', f)
    return os.path.normcase(os.path.abspath(path))


def _remap_path_list_op(list_op, old_prefix, new_prefix):
    for field in ('explicitItems', 'prependedItems', 'appendedItems', 'addedItems', 'orderedItems'):
        items = list(getattr(list_op, field, ()))
        if not items:
            continue
        changed = False
        remapped = []
        for p in items:
            if p.HasPrefix(old_prefix):
                remapped.append(p.ReplacePrefix(old_prefix, new_prefix))
                changed = True
            else:
                remapped.append(p)
        if changed:
            setattr(list_op, field, remapped)


def _remap_material_spec_paths(layer, old_prefix, new_prefix):
    if old_prefix == new_prefix:
        return
    root_spec = layer.GetPrimAtPath(new_prefix)
    if not root_spec:
        return
    stack = [root_spec]
    while stack:
        ps = stack.pop()
        for attr in ps.attributes:
            _remap_path_list_op(attr.connectionPathList, old_prefix, new_prefix)
        for rel in ps.relationships:
            _remap_path_list_op(rel.targetPathList, old_prefix, new_prefix)
        stack.extend(ps.nameChildren.values())


def _material_disk_cache_path(cache_key):
    cache_dir = _shared_cache_dir('materials')
    return cache_dir, os.path.join(cache_dir, f'{cache_key}.usdc')


def _load_cached_material_layer(cache_key):
    from pxr import Sdf

    cached = _MATERIAL_SHADER_CACHE.pop(cache_key, None)
    if cached is not None:
        _MATERIAL_SHADER_CACHE[cache_key] = cached
        return cached
    _cache_dir, disk_usdc = _material_disk_cache_path(cache_key)
    if not os.path.isfile(disk_usdc):
        return None
    try:
        disk_layer = Sdf.Layer.FindOrOpen(disk_usdc)
        if not disk_layer:
            return None
        root_scope = disk_layer.GetPrimAtPath('/_MatCache')
        if not root_scope or not root_scope.nameChildren:
            return None
        cached_path = next(iter(root_scope.nameChildren.values())).path
        _touch_cache_file(disk_usdc)
        entry = (cached_path, disk_layer)
        if len(_MATERIAL_SHADER_CACHE) >= _MAX_MATERIAL_SHADER_CACHE:
            _MATERIAL_SHADER_CACHE.pop(next(iter(_MATERIAL_SHADER_CACHE)))
        _MATERIAL_SHADER_CACHE[cache_key] = entry
        return entry
    except Exception:
        try:
            os.remove(disk_usdc)
        except OSError:
            pass
        return None


def _store_cached_material_layer(cache_key, src_layer, src_path):
    from pxr import Sdf

    cached_path = Sdf.Path('/_MatCache').AppendChild(src_path.name)
    shader_layer = Sdf.Layer.CreateAnonymous('material_shader.usdc')
    Sdf.CreatePrimInLayer(shader_layer, cached_path.GetParentPath())
    Sdf.CopySpec(src_layer, src_path, shader_layer, cached_path)
    _remap_material_spec_paths(shader_layer, src_path, cached_path)
    if len(_MATERIAL_SHADER_CACHE) >= _MAX_MATERIAL_SHADER_CACHE:
        _MATERIAL_SHADER_CACHE.pop(next(iter(_MATERIAL_SHADER_CACHE)))
    _MATERIAL_SHADER_CACHE[cache_key] = (cached_path, shader_layer)
    try:
        cache_dir, disk_usdc = _material_disk_cache_path(cache_key)
        if not os.path.isfile(disk_usdc):
            os.makedirs(cache_dir, exist_ok=True)
            tmp_usdc = os.path.join(cache_dir, f'{cache_key}.{os.getpid()}.tmp.usdc')
            try:
                if shader_layer.Export(tmp_usdc):
                    os.replace(tmp_usdc, disk_usdc)
                    _prune_disk_caches(keep_paths=(disk_usdc,))
            finally:
                if os.path.exists(tmp_usdc):
                    try:
                        os.remove(tmp_usdc)
                    except OSError:
                        pass
    except Exception:
        pass


def author_materialx(stage,settings,files,procedural_subgraph=None):
    from pxr import UsdShade,UsdGeom,Sdf,Gf,Sdr
    procedural_mtlx = _procedural_mtlx()
    m=materialx_settings(settings,files)
    texture_paths = {k: _resolve_live_texture_path(v) for k, v in _material_texture_paths(m, files).items()}
    procedural_subgraph = procedural_mtlx.bind_texture_files(procedural_subgraph, files)
    # Resolve UV primvar: prefer standard 'st', but auto-detect groom root UVs on BasisCurves
    # when 'st' is absent so fur/hair textures sample root UVs rather than along-strand coords.
    uv_primvar='st'
    uv_mode=str(m.get('uvMode') or 'auto').strip().lower()
    if uv_mode not in ('auto','root','strand'):
        uv_mode='auto'
    proc_strand_attrs=set()
    if isinstance(procedural_subgraph,dict):
        for pn in (procedural_subgraph.get('nodes') or []):
            pd=(pn.get('data') or {})
            if pd.get('kind')=='uv':
                gp=str(((pd.get('params') or {}).get('geomprop') or '')).strip()
                if gp in ('orchflow:strand_uv','strand_uv'):
                    proc_strand_attrs.add(gp)
    target_paths=m.get('bindingTargets') or []
    if target_paths and stage.GetDefaultPrim():
        from pxr import Usd,Vt
        def _iter_target_prims():
            for t in target_paths:
                if t=='*':
                    for p in Usd.PrimRange(stage.GetDefaultPrim(),Usd.TraverseInstanceProxies()):
                        yield p
                elif isinstance(t,str) and t.startswith('/'):
                    tp=stage.GetPrimAtPath(Sdf.Path(t))
                    if tp and tp.IsValid():
                        for p in Usd.PrimRange(tp,Usd.TraverseInstanceProxies()):
                            yield p

        def _ensure_strand_uv(attr_name):
            authored=False
            for p in _iter_target_prims():
                if not p.IsA(UsdGeom.BasisCurves) or p.IsInstanceProxy():
                    continue
                if globals().get('_SKIP_SIMULATION', False):
                    # Inspection needs the connection and prim paths, not per-point UVs.
                    return True
                pv=UsdGeom.PrimvarsAPI(p)
                if not pv.HasPrimvar(attr_name):
                    counts=UsdGeom.BasisCurves(p).GetCurveVertexCountsAttr().Get()
                    if counts:
                        import numpy as np
                        lengths = np.maximum(np.asarray(counts, dtype=np.int64), 0)
                        ends = np.cumsum(lengths)
                        point_count = int(ends[-1])
                        if point_count:
                            uvs = np.empty((point_count, 2), dtype=np.float32)
                            strand_ids = np.arange(len(lengths), dtype=np.uint64)
                            strand_u = ((strand_ids * 2654435761) & 0xFFFF) / 65535.0
                            uvs[:, 0] = np.repeat(strand_u, lengths)
                            offsets = np.arange(point_count) - np.repeat(ends - lengths, lengths)
                            np.divide(offsets, np.repeat(np.maximum(lengths - 1, 1), lengths), out=uvs[:, 1])
                            pv.CreatePrimvar(attr_name,Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uvs))
                            authored=True
                else:
                    authored=True
            return authored

        for gp in proc_strand_attrs:
            _ensure_strand_uv(gp)

        if uv_mode=='strand':
            if _ensure_strand_uv('orchflow:strand_uv'):
                uv_primvar='orchflow:strand_uv'
        else:
            has_st=False
            root_uv_candidate=None
            for p in _iter_target_prims():
                pv=UsdGeom.PrimvarsAPI(p)
                if not has_st and (pv.HasPrimvar('st') or pv.HasPrimvar('uv')):
                    has_st=True
                if root_uv_candidate is None and p.IsA(UsdGeom.BasisCurves):
                    for cand in ('groom_root_uv','root_uv','uv_root'):
                        if pv.HasPrimvar(cand):
                            root_uv_candidate=cand
                            break
                if uv_mode=='auto' and has_st:
                    break
                if uv_mode=='root' and root_uv_candidate:
                    break
            if uv_mode=='root':
                if root_uv_candidate:
                    uv_primvar=root_uv_candidate
            elif not has_st and root_uv_candidate:
                uv_primvar=root_uv_candidate

    # A changed network receives a new Hydra material identity. Delegates may retain
    # properties/textures when a material is replaced at an existing scene path.
    # Strip transient per-project dependency IDs when resolved texture paths are present
    # so identical materials share the exact same canonical identity and compiled cache
    # across all Sublayer projects and Blender imports.
    import hashlib,json
    proc_hash=procedural_mtlx.subgraph_hash(procedural_subgraph)
    identity_payload={
        k: v for k, v in m.items()
        if k not in ('bindingTargets', '_skipBinding')
        and not (k in texture_paths)
    }
    identity_payload.update(_proceduralGraphHash=proc_hash, _uvPrimvar=uv_primvar)
    if texture_paths:
        identity_payload['_texturePaths'] = {
            k: _canonical_texture_path_for_hash(v) for k, v in texture_paths.items()
        }
    if procedural_subgraph:
        images = []
        for n in procedural_subgraph['nodes']:
            if n['data']['kind'] == 'image2d':
                params = dict(n['data'].get('params') or {})
                if params.get('file'):
                    params.pop('dependencyId', None)
                    params['file'] = _canonical_texture_path_for_hash(params['file'])
                images.append(params)
        if images:
            identity_payload['_proceduralImages'] = images
    identity=hashlib.sha256(json.dumps(identity_payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]
    path=stage.GetDefaultPrim().GetPath().AppendChild('_OrchFlowMaterials').AppendChild(m['name']+'_'+identity)
    while stage.GetPrimAtPath(path):path=path.GetParentPath().AppendChild(path.name+'_')
    shader_values = procedural_mtlx.subgraph_value_signature(procedural_subgraph)
    value_hash = hashlib.sha256(json.dumps(shader_values, sort_keys=True).encode()).hexdigest()
    edit_target = stage.GetEditTarget()
    layer = edit_target.GetLayer()
    spec_path = edit_target.MapToSpecPath(path)
    cacheable = spec_path == path
    skip_sdr = bool(os.environ.get('ORCHFLOW_SKIP_SDR_CHECK'))
    shader_key = hashlib.sha256(
        f"v1|{m['name']}|{identity}|{value_hash}|{int(skip_sdr)}".encode('utf-8')
    ).hexdigest()[:32]
    cached = _load_cached_material_layer(shader_key) if cacheable else None
    if cached is not None:
        cached_path, cached_layer = cached
        stage.DefinePrim(path.GetParentPath())
        Sdf.CreatePrimInLayer(layer, spec_path.GetParentPath())
        Sdf.CopySpec(cached_layer, cached_path, layer, spec_path)
        _remap_material_spec_paths(layer, cached_path, spec_path)
        material = UsdShade.Material.Get(stage, path)
        _bind_authored_material(stage, material, m['bindingTargets'], settings)
        return material

    required_ids=['ND_standard_surface_surfaceshader','ND_image_color3','ND_image_float','ND_geompropvalue_vector2']
    if m.get('normalTextureDependencyId'):required_ids.append('ND_normalmap_float')
    if m.get('bumpTextureDependencyId') and not m.get('normalTextureDependencyId'):required_ids.append('ND_bump_vector3')
    if not skip_sdr:
        for identifier in required_ids:
            if not Sdr.Registry().GetShaderNodeByIdentifier(identifier):raise ValueError('MaterialX shader definition unavailable: '+identifier)
    material=UsdShade.Material.Define(stage,path)
    surface=UsdShade.Shader.Define(stage,path.AppendChild('StandardSurface'));surface.CreateIdAttr('ND_standard_surface_surfaceshader')
    surface.CreateOutput('out',Sdf.ValueTypeNames.Token);material.CreateSurfaceOutput('mtlx').ConnectToSource(surface.ConnectableAPI(),'out')
    preview=UsdShade.Shader.Define(stage,path.AppendChild('PreviewSurface'));preview.CreateIdAttr('UsdPreviewSurface');preview.CreateOutput('surface',Sdf.ValueTypeNames.Token);material.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(),'surface')

    # Physical parameters with safe defaults (distinguish 0.0 from None)
    def val(key,default):
        v=m.get(key)
        return default if v is None else float(v)

    def safe_vec3f(val, default=(1.0, 1.0, 1.0)):
        if val is None:
            return Gf.Vec3f(*default)
        try:
            return Gf.Vec3f(*(float(x) for x in val))
        except Exception:
            return Gf.Vec3f(*default)

    base_weight=val('baseWeight',1.0)
    base_c=m.get('baseColor') or [.7,.35,.15]
    metalness=val('metalness',0.0)
    roughness=val('roughness',0.4)
    specular=val('specular',0.5)
    specular_ior=val('specularIor',1.5)
    spec_c=m.get('specularColor') or [1.0,1.0,1.0]

    transmission=val('transmission',0.0)
    trans_c=m.get('transmissionColor') or [1.0,1.0,1.0]
    emission=val('emission',0.0)
    emit_c=m.get('emissionColor') or [1.0,1.0,1.0]
    coat=val('coat',0.0)
    coat_roughness=val('coatRoughness',0.1)
    coat_c=m.get('coatColor') or [1.0,1.0,1.0]
    sheen=val('sheen',0.0)
    sheen_roughness=val('sheenRoughness',0.3)
    sheen_c=m.get('sheenColor') or [1.0,1.0,1.0]
    subsurface=val('subsurface',0.0)
    sub_c=m.get('subsurfaceColor') or [1.0,1.0,1.0]
    opacity=val('opacity',1.0)

    # Standard Surface inputs
    surface.CreateInput('base',Sdf.ValueTypeNames.Float).Set(base_weight)
    surface.CreateInput('base_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(base_c, (.7, .35, .15)))
    surface.CreateInput('metalness',Sdf.ValueTypeNames.Float).Set(metalness)
    surface.CreateInput('specular',Sdf.ValueTypeNames.Float).Set(specular)
    surface.CreateInput('specular_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(spec_c))
    surface.CreateInput('specular_roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    surface.CreateInput('specular_IOR',Sdf.ValueTypeNames.Float).Set(specular_ior)

    surface.CreateInput('transmission',Sdf.ValueTypeNames.Float).Set(transmission)
    surface.CreateInput('transmission_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(trans_c))
    surface.CreateInput('emission',Sdf.ValueTypeNames.Float).Set(emission)
    surface.CreateInput('emission_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(emit_c))
    surface.CreateInput('coat',Sdf.ValueTypeNames.Float).Set(coat)
    surface.CreateInput('coat_roughness',Sdf.ValueTypeNames.Float).Set(coat_roughness)
    surface.CreateInput('coat_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(coat_c))
    surface.CreateInput('sheen',Sdf.ValueTypeNames.Float).Set(sheen)
    surface.CreateInput('sheen_roughness',Sdf.ValueTypeNames.Float).Set(sheen_roughness)
    surface.CreateInput('sheen_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(sheen_c))
    surface.CreateInput('subsurface',Sdf.ValueTypeNames.Float).Set(subsurface)
    surface.CreateInput('subsurface_color',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(sub_c))
    sss_rad=safe_vec3f(m.get('subsurfaceRadius'))
    surface.CreateInput('subsurface_radius',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(max(0.005, float(sss_rad[0])), max(0.005, float(sss_rad[1])), max(0.005, float(sss_rad[2]))))
    surface.CreateInput('subsurface_scale',Sdf.ValueTypeNames.Float).Set(max(1e-4, float(val('subsurfaceScale',1.0))))
    _thin_name = str(m.get('name') or '').lower()
    _is_eye_film = transmission > 0.5 and any(
        k in _thin_name for k in ('eye', 'tear', 'cornea', 'shell', 'cartilage', 'saliva', 'lacrimal', 'wet')
    )
    _auto_thin = transmission > 0.5 and (specular_ior < 1.15 or _is_eye_film)
    # Thin eye/tear/cornea shells sit micrometers in front of the eyeball; in RTX Path Tracing,
    # pure transmission (opacity=1.0) spawns a secondary ray whose self-intersection epsilon can
    # skip past the iris behind it. Fractional cutout opacity passes primary rays cleanly via any-hit
    # while keeping wet corneal specular highlights.
    if _is_eye_film and opacity >= 0.99 and not m.get('opacityTexture') and not m.get('opacityTextureDependencyId'):
        opacity = 0.12
    surface.CreateInput('opacity',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(opacity))
    if bool(m.get('thinWalled')) or _auto_thin:
        surface.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(True)

    # Dual-context UsdPreviewSurface fallback (weighted diffuse/subsurface for rasterizers)
    diffuse_mult=base_weight*(1.0-subsurface)*(1.0-metalness)*(1.0-transmission)
    subsurface_mult=subsurface*(1.0-metalness)*(1.0-transmission)
    preview_diffuse=[diffuse_mult*base_c[i]+subsurface_mult*sub_c[i] for i in range(3)]
    preview.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f(preview_diffuse, (.7, .35, .15)))
    preview.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metalness)
    preview.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    preview.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(specular_ior)
    preview.CreateInput('useSpecularWorkflow',Sdf.ValueTypeNames.Int).Set(0)
    preview.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(safe_vec3f([c*emission for c in emit_c], (0, 0, 0)))
    preview.CreateInput('clearcoat',Sdf.ValueTypeNames.Float).Set(coat)
    preview.CreateInput('clearcoatRoughness',Sdf.ValueTypeNames.Float).Set(coat_roughness)
    preview.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)

    # Helper: shared UV and PreviewUV coordinates
    uv_nodes={}
    def get_uv_coord(space='uv'):
        if space in uv_nodes:return uv_nodes[space]
        if space=='object':
            pos=UsdShade.Shader.Define(stage,path.AppendChild('Pos_object'));pos.CreateIdAttr('ND_position_vector3');pos.CreateInput('space',Sdf.ValueTypeNames.String).Set('object');pos.CreateOutput('out',Sdf.ValueTypeNames.Float3)
            uv_nodes[space]=(pos,None)
            return uv_nodes[space]
        uv=UsdShade.Shader.Define(stage,path.AppendChild('UV_st'));uv.CreateIdAttr('ND_geompropvalue_vector2');uv.CreateInput('geomprop',Sdf.ValueTypeNames.String).Set(uv_primvar);uv.CreateOutput('out',Sdf.ValueTypeNames.Float2)
        puv=UsdShade.Shader.Define(stage,path.AppendChild('PreviewUV_st'));puv.CreateIdAttr('UsdPrimvarReader_float2');puv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set(uv_primvar);puv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        uv_nodes[space]=(uv,puv)
        return uv_nodes[space]

    # Texture maps
    texture_mappings=[
        ('baseColorTextureDependencyId','base_color','diffuseColor','color3','srgb_texture'),
        ('roughnessTextureDependencyId','specular_roughness','roughness','float','raw'),
        ('metallicTextureDependencyId','metalness','metallic','float','raw'),
        ('emissionTextureDependencyId','emission_color','emissiveColor','color3','srgb_texture'),
        ('opacityTextureDependencyId','opacity','opacity','color3','raw'),
        ('transmissionTextureDependencyId','transmission',None,'float','raw'),
    ]
    for key,port,preview_port,kind,cspace in texture_mappings:
        if not m.get(key):continue
        asset=texture_paths[key]
        uv,puv=get_uv_coord('uv')
        name_suffix='_'+kind if kind in ('color3','float') and port=='base_color' else '_'+port
        image=UsdShade.Shader.Define(stage,path.AppendChild('Image'+name_suffix));image.CreateIdAttr('ND_image_'+kind)
        file=image.CreateInput('file',Sdf.ValueTypeNames.Asset);file.Set(Sdf.AssetPath(asset));file.GetAttr().SetColorSpace(cspace)
        image.CreateInput('texcoord',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'out')
        image.CreateOutput('out',Sdf.ValueTypeNames.Color3f if kind=='color3' else Sdf.ValueTypeNames.Float)
        surface.GetInput(port).ConnectToSource(image.ConnectableAPI(),'out')
        if port=='base_color' and subsurface>0.0:
            surface.GetInput('subsurface_color').ConnectToSource(image.ConnectableAPI(),'out')
        if preview_port and puv:
            texture=UsdShade.Shader.Define(stage,path.AppendChild('PreviewTexture'+name_suffix));texture.CreateIdAttr('UsdUVTexture')
            texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset))
            texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if cspace=='srgb_texture' else 'raw')
            texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(puv.ConnectableAPI(),'result')
            output='rgb' if kind=='color3' else 'r'
            texture.CreateOutput(output,Sdf.ValueTypeNames.Float3 if kind=='color3' else Sdf.ValueTypeNames.Float)
            preview.GetInput(preview_port).ConnectToSource(texture.ConnectableAPI(),output)

    # Normal map
    if m.get('normalTextureDependencyId'):
        asset=texture_paths['normalTextureDependencyId']
        uv,puv=get_uv_coord('uv')
        n_img=UsdShade.Shader.Define(stage,path.AppendChild('Image_normal'));n_img.CreateIdAttr('ND_image_vector3')
        n_file=n_img.CreateInput('file',Sdf.ValueTypeNames.Asset);n_file.Set(Sdf.AssetPath(asset));n_file.GetAttr().SetColorSpace('raw')
        n_img.CreateInput('texcoord',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'out')
        n_img.CreateOutput('out',Sdf.ValueTypeNames.Float3)
        normalmap=UsdShade.Shader.Define(stage,path.AppendChild('NormalMap'));normalmap.CreateIdAttr('ND_normalmap_float')
        normalmap.CreateInput('in',Sdf.ValueTypeNames.Float3).ConnectToSource(n_img.ConnectableAPI(),'out')
        normalmap.CreateInput('scale',Sdf.ValueTypeNames.Float).Set(1.0)
        normalmap.CreateOutput('out',Sdf.ValueTypeNames.Float3)
        surface.CreateInput('normal',Sdf.ValueTypeNames.Float3).ConnectToSource(normalmap.ConnectableAPI(),'out')
        if puv:
            p_ntex=UsdShade.Shader.Define(stage,path.AppendChild('PreviewNormalTexture'));p_ntex.CreateIdAttr('UsdUVTexture')
            p_ntex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset))
            p_ntex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw')
            p_ntex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(puv.ConnectableAPI(),'result')
            p_ntex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
            preview.CreateInput('normal',Sdf.ValueTypeNames.Float3).ConnectToSource(p_ntex.ConnectableAPI(),'rgb')
    elif m.get('bumpTextureDependencyId'):
        asset=texture_paths['bumpTextureDependencyId']
        uv,puv=get_uv_coord('uv')
        b_img=UsdShade.Shader.Define(stage,path.AppendChild('Image_bump'));b_img.CreateIdAttr('ND_image_float')
        b_file=b_img.CreateInput('file',Sdf.ValueTypeNames.Asset);b_file.Set(Sdf.AssetPath(asset));b_file.GetAttr().SetColorSpace('raw')
        b_img.CreateInput('texcoord',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'out')
        b_img.CreateOutput('out',Sdf.ValueTypeNames.Float)
        bump=UsdShade.Shader.Define(stage,path.AppendChild('Bump'));bump.CreateIdAttr('ND_bump_vector3')
        bump.CreateInput('height',Sdf.ValueTypeNames.Float).ConnectToSource(b_img.ConnectableAPI(),'out')
        bump.CreateInput('scale',Sdf.ValueTypeNames.Float).Set(float(m.get('bumpScale',0.002)))
        bump.CreateOutput('out',Sdf.ValueTypeNames.Float3)
        surface.CreateInput('normal',Sdf.ValueTypeNames.Float3).ConnectToSource(bump.ConnectableAPI(),'out')

    # Procedural generators (legacy scalar/noise config; keep UsdPreviewSurface clean)
    def author_procedural(slot_name, target_input, is_color):
        proc=m.get(slot_name)
        if not proc or not isinstance(proc,dict) or proc.get('type') in (None,'none'):return
        ptype=proc['type']
        space=proc.get('space','uv')
        coord_node,_=get_uv_coord('object' if space=='object' or '3d' in ptype else 'uv')
        kind='color3' if is_color else 'float'
        node_name=f'Procedural_{slot_name}'
        amp=proc.get('amplitude',1.0)
        if ptype in ('noise2d','noise3d','fractal3d'):
            proc_id=f'ND_{ptype}_{kind}'
            if Sdr.Registry().GetShaderNodeByIdentifier(proc_id) or os.environ.get('ORCHFLOW_SKIP_SDR_CHECK'):
                shader=UsdShade.Shader.Define(stage,path.AppendChild(node_name));shader.CreateIdAttr(proc_id)
                if '2d' in ptype and coord_node:
                    shader.CreateInput('texcoord',Sdf.ValueTypeNames.Float2).ConnectToSource(coord_node.ConnectableAPI(),'out')
                elif '3d' in ptype and coord_node:
                    shader.CreateInput('position',Sdf.ValueTypeNames.Float3).ConnectToSource(coord_node.ConnectableAPI(),'out')
                if is_color:
                    shader.CreateInput('amplitude',Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(amp,amp,amp))
                else:
                    shader.CreateInput('amplitude',Sdf.ValueTypeNames.Float).Set(amp)
                if ptype=='fractal3d':
                    shader.CreateInput('octaves',Sdf.ValueTypeNames.Int).Set(int(proc.get('octaves',3)))
                out_type=Sdf.ValueTypeNames.Color3f if is_color else Sdf.ValueTypeNames.Float
                shader.CreateOutput('out',out_type)
                target_input.ConnectToSource(shader.ConnectableAPI(),'out')
        elif ptype == 'worley2d':
            proc_id='ND_worleynoise2d_float'
            if Sdr.Registry().GetShaderNodeByIdentifier(proc_id) or os.environ.get('ORCHFLOW_SKIP_SDR_CHECK'):
                shader=UsdShade.Shader.Define(stage,path.AppendChild(node_name));shader.CreateIdAttr(proc_id)
                if coord_node:
                    shader.CreateInput('texcoord',Sdf.ValueTypeNames.Float2).ConnectToSource(coord_node.ConnectableAPI(),'out')
                shader.CreateOutput('out',Sdf.ValueTypeNames.Float)
                if is_color:
                    conv=UsdShade.Shader.Define(stage,path.AppendChild(node_name+'_conv'));conv.CreateIdAttr('ND_convert_float_color3')
                    conv.CreateInput('in',Sdf.ValueTypeNames.Float).ConnectToSource(shader.ConnectableAPI(),'out')
                    conv.CreateOutput('out',Sdf.ValueTypeNames.Color3f)
                    target_input.ConnectToSource(conv.ConnectableAPI(),'out')
                else:
                    target_input.ConnectToSource(shader.ConnectableAPI(),'out')

    author_procedural('proceduralBaseColor',surface.GetInput('base_color'),True)
    author_procedural('proceduralRoughness',surface.GetInput('specular_roughness'),False)

    if procedural_subgraph:
        base_values={
            'base': base_weight,
            'base_color': base_c,
            'metalness': metalness,
            'specular': specular,
            'specular_color': spec_c,
            'specular_roughness': roughness,
            'specular_IOR': specular_ior,
            'transmission': transmission,
            'transmission_color': trans_c,
            'emission': emission,
            'emission_color': emit_c,
            'coat': coat,
            'coat_roughness': coat_roughness,
            'coat_color': coat_c,
            'sheen': sheen,
            'sheen_roughness': sheen_roughness,
            'sheen_color': sheen_c,
            'subsurface': subsurface,
            'subsurface_color': sub_c,
            'subsurface_radius': m.get('subsurfaceRadius') or [1.0, 1.0, 1.0],
            'subsurface_scale': val('subsurfaceScale', 1.0),
            'opacity': [opacity, opacity, opacity],
        }
        procedural_mtlx.author_procedural_graph_usd(
            stage, path, surface, procedural_subgraph, get_uv_coord, base_values
        )

    if cacheable:
        _store_cached_material_layer(shader_key, layer, spec_path)
    _bind_authored_material(stage, material, m['bindingTargets'], settings)
    return material


def _bind_authored_material(stage, material, targets, settings):
    from pxr import UsdShade
    if not settings.get('_skipBinding'):
        for target in targets:
            prim=stage.GetDefaultPrim() if target=='*' else stage.GetPrimAtPath(target)
            if not prim or prim.IsPseudoRoot() or prim.IsInstanceProxy():raise ValueError('MaterialX binding target is missing or inside an instance. Select the instance root to preserve sharing: '+target)
            for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.full, UsdShade.Tokens.preview):
                _, existing_rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose=purpose)
                if (
                    existing_rel
                    and existing_rel.IsValid()
                    and existing_rel.GetPrim().GetPath() != prim.GetPath()
                    and not existing_rel.GetPrim().IsInstanceProxy()
                    and UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(existing_rel) == UsdShade.Tokens.strongerThanDescendants
                ):
                    UsdShade.MaterialBindingAPI.SetMaterialBindingStrength(
                        existing_rel, UsdShade.Tokens.weakerThanDescendants
                    )
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            # Purpose-specific incoming bindings otherwise take precedence over allPurpose.
            for purpose in (UsdShade.Tokens.full,UsdShade.Tokens.preview):
                UsdShade.MaterialBindingAPI(prim).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose=purpose)


def _project_background_surfaces(stage, root, aspect, settings):
    import math
    from pxr import Gf, UsdGeom

    def setting(key, low, high):
        value = settings.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f'Invalid Background Plane parallax setting: {key}')
        return float(value)

    tangent = math.tan(math.radians(setting('verticalFov', 15, 100)) / 2)
    height = setting('cameraHeight', 0.1, 100)
    ground_break = setting('groundBreak', 0.05, 0.45)
    spacing = setting('depthSpacing', 0.1, 1000)
    facade_depth = height / (tangent * (1 - 2 * ground_break))
    skyline_break = 0.72
    far_depth = facade_depth + spacing
    camera = UsdGeom.Camera.Define(stage, root.AppendChild('ReferenceCamera'))
    camera.GetPrim().SetCustomDataByKey('sublayer:backdropReference', True)
    camera.AddTranslateOp().Set(Gf.Vec3d(0, height, 0))
    camera.CreateFocalLengthAttr(50.0)
    camera.CreateVerticalApertureAttr(100 * tangent)
    camera.CreateHorizontalApertureAttr(100 * tangent * aspect)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, max(1000, far_depth * 4)))
    meshes = []
    for name, start, end, strips in (
        ('Ground', 0.0, ground_break, 96),
        ('Facade', ground_break, skyline_break, 1),
        ('Skyline', skyline_break, 1.0, 96),
    ):
        points, uv, faces = [], [], []
        for row in range(strips + 1):
            t = row / strips
            v = start + (end - start) * t
            ray_y = (2 * v - 1) * tangent
            if name == 'Ground':
                depth = -height / ray_y
            elif name == 'Facade':
                depth = facade_depth
            else:
                # Interpolate inverse depth to join the facade to a single receding plane.
                depth = 1 / ((1 - t) / facade_depth + t / far_depth)
            half_width = depth * tangent * aspect
            y = height + ray_y * depth
            points.extend([(-half_width, y, -depth), (half_width, y, -depth)])
            uv.extend([(0, v), (1, v)])
            if row:
                i = 2 * row
                faces.extend([i - 2, i - 1, i + 1, i])
        meshes.append(_background_mesh(stage, root.AppendChild(name), points, uv, faces))
    shapes = settings.get('projectionShapes', [])
    if not isinstance(shapes, list) or len(shapes) > 64:
        raise ValueError('Invalid Background Plane projection shapes')
    seen = set()
    for shape in shapes:
        mesh = _project_background_shape(stage, root, aspect, tangent, height, shape, seen)
        if mesh is not None:
            meshes.append(mesh)
    return meshes


def _clip_projection_polygon(points, plane):
    if not points:
        return points
    clipped = []
    previous = points[-1]
    previous_distance = plane(previous)
    for point in points:
        distance = plane(point)
        if (distance >= 0) != (previous_distance >= 0):
            factor = previous_distance / (previous_distance - distance)
            clipped.append(previous + factor * (point - previous))
        if distance >= 0:
            clipped.append(point)
        previous, previous_distance = point, distance
    return clipped


def _project_background_shape(stage, root, aspect, tangent, camera_height, shape, seen):
    import math
    import re
    from pxr import Gf, UsdGeom

    if not isinstance(shape, dict):
        raise ValueError('Invalid Background Plane projection shape')
    key, kind, name = shape.get('id'), shape.get('shape', 'box'), shape.get('name')
    transform = shape.get('transform')
    if (not isinstance(key, str) or not re.fullmatch(r'[a-zA-Z0-9_]{1,64}', key) or key in seen
            or kind not in ('box', 'card') or not isinstance(name, str) or len(name.encode('utf-8')) > 256
            or type(shape.get('enabled', True)) is not bool or not isinstance(transform, dict)):
        raise ValueError('Invalid Background Plane projection shape')
    seen.add(key)
    matrix = _build_transform_matrix(transform)
    if any(axis <= 0 for axis in transform.get('scale', [1, 1, 1])) or not math.isfinite(matrix.GetDeterminant()):
        raise ValueError('Projection shape scale must be positive and finite')
    if not shape.get('enabled', True):
        return None

    eye = Gf.Vec3d(0, camera_height, 0)
    x_tangent = tangent * aspect
    planes = (
        lambda p: -p[2] - 0.01,
        lambda p: -p[2] * x_tangent + p[0],
        lambda p: -p[2] * x_tangent - p[0],
        lambda p: -p[2] * tangent + p[1],
        lambda p: -p[2] * tangent - p[1],
    )
    x, y, z = Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 1, 0), Gf.Vec3d(0, 0, 1)
    surfaces = [(Gf.Vec3d(0), x, y)] if kind == 'card' else [
        (0.5 * z, x, y), (-0.5 * z, -x, y),
        (0.5 * x, -z, y), (-0.5 * x, z, y),
        (0.5 * y, x, -z), (-0.5 * y, x, z),
    ]
    points, uv, counts = [], [], []
    divisions = 12
    for center, u, v in surfaces:
        corner = matrix.Transform(center - 0.5 * (u + v)) - eye
        du, dv = matrix.TransformDir(u), matrix.TransformDir(v)
        if kind == 'box' and Gf.Dot(Gf.Cross(du, dv), -corner) <= 0:
            continue
        if any(all(plane(point) < 0 for point in (corner, corner + du, corner + dv, corner + du + dv)) for plane in planes):
            continue
        step_u, step_v = du / divisions, dv / divisions
        for row in range(divisions):
            for col in range(divisions):
                origin = corner + col * step_u + row * step_v
                polygon = [origin, origin + step_u, origin + step_u + step_v, origin + step_v]
                for plane in planes:
                    polygon = _clip_projection_polygon(polygon, plane)
                if len(polygon) < 3:
                    continue
                counts.append(len(polygon))
                for p in polygon:
                    points.append(p + eye)
                    u_value = 0.5 * (1 + p[0] / (-p[2] * x_tangent))
                    v_value = 0.5 * (1 + p[1] / (-p[2] * tangent))
                    uv.append((min(1, max(0, u_value)), min(1, max(0, v_value))))
    if not points:
        return None
    shapes = root.AppendChild('ProjectionShapes')
    UsdGeom.Xform.Define(stage, shapes)
    mesh = _background_mesh(stage, shapes.AppendChild('Shape_' + key), points, uv, list(range(len(points))), counts)
    mesh.GetPrim().SetDisplayName(name)
    mesh.CreateDoubleSidedAttr(kind == 'card')
    return mesh


def _background_mesh(stage, path, points, uv, faces, counts=None):
    from pxr import Sdf, UsdGeom

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
    mesh.CreateFaceVertexCountsAttr(counts if counts is not None else [4] * (len(faces) // 4))
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex,
    ).Set(uv)
    return mesh


def author_background_plane(stage, node, files):
    from PIL import Image
    from pxr import Sdf, UsdGeom, UsdShade

    image_id = node.get('inputDependencyId')
    path = files.get(image_id)
    if not path:
        raise ValueError('Background Plane needs a linked PNG or JPEG image')
    try:
        with Image.open(path, formats=('PNG', 'JPEG')) as image:
            width, height = image.size
            has_alpha = 'A' in image.getbands() or 'transparency' in image.info
    except OSError as exc:
        raise ValueError(f'Cannot open Background Plane image: {path} ({exc})') from exc

    path = Sdf.Path('/Scene/BackgroundPlane')
    settings = node.get('backgroundParallax')
    if settings is not None and (not isinstance(settings, dict) or type(settings.get('enabled', True)) is not bool):
        raise ValueError('Invalid Background Plane parallax settings')
    if settings is not None and settings.get('enabled', True):
        placement = UsdGeom.Xform.Define(stage, path)
        meshes = _project_background_surfaces(stage, path, width / height, settings)
    else:
        half_height = height / (2 * width)
        placement = _background_mesh(stage, path, [
            (-0.5, -half_height, 0), (0.5, -half_height, 0),
            (0.5, half_height, 0), (-0.5, half_height, 0),
        ], [(0, 0), (1, 0), (1, 1), (0, 1)], [0, 1, 2, 3])
        meshes = [placement]
    apply_transform(stage, node, placement)
    material = author_materialx(stage, {
        'name': 'BackgroundEmission',
        'bindingTargets': [str(mesh.GetPath()) for mesh in meshes],
        'baseWeight': 0.0,
        'specular': 0.0,
        'specularIor': 1.0,
        'emission': 1.0,
        'emissionTextureDependencyId': image_id,
    }, files)
    material.GetPrim().SetCustomDataByKey('sublayer:backgroundPlane', True)
    if has_alpha:
        material_path = material.GetPath()
        texture = UsdShade.Shader.Get(stage, material_path.AppendChild('PreviewTexture_emission_color'))
        alpha = texture.CreateOutput('a', Sdf.ValueTypeNames.Float)
        preview, *_ = material.ComputeSurfaceSource()
        preview.GetInput('opacity').ConnectToSource(alpha)

        image = UsdShade.Shader.Define(stage, material_path.AppendChild('Image_alpha'))
        image.CreateIdAttr('ND_image_color4')
        asset = image.CreateInput('file', Sdf.ValueTypeNames.Asset)
        asset.Set(texture.GetInput('file').Get())
        asset.GetAttr().SetColorSpace('raw')
        uv = UsdShade.Shader.Get(stage, material_path.AppendChild('UV_st'))
        image.CreateInput('texcoord', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.GetOutput('out'))
        extract = UsdShade.Shader.Define(stage, material_path.AppendChild('ExtractAlpha'))
        extract.CreateIdAttr('ND_extract_color4')
        extract.CreateInput('in', Sdf.ValueTypeNames.Color4f).ConnectToSource(image.CreateOutput('out', Sdf.ValueTypeNames.Color4f))
        extract.CreateInput('index', Sdf.ValueTypeNames.Int).Set(3)
        convert = UsdShade.Shader.Define(stage, material_path.AppendChild('AlphaToOpacity'))
        convert.CreateIdAttr('ND_convert_float_color3')
        convert.CreateInput('in', Sdf.ValueTypeNames.Float).ConnectToSource(extract.CreateOutput('out', Sdf.ValueTypeNames.Float))
        surface, *_ = material.ComputeSurfaceSource('mtlx')
        surface.GetInput('opacity').ConnectToSource(convert.CreateOutput('out', Sdf.ValueTypeNames.Color3f))


def materialx_document(request):
    """Portable standard_surface document; output is returned until explicitly saved."""
    import xml.etree.ElementTree as ET
    files={d['id']:d['path'] for d in request.get('dependencies',[])}
    m=materialx_settings(request.get('materialX') or {},files)
    texture_paths = _material_texture_paths(m, files)
    root=ET.Element('materialx',version='1.38')
    surface=ET.SubElement(root,'standard_surface',name='Surface',type='surfaceshader')
    def input(name,kind,value):return ET.SubElement(surface,'input',name=name,type=kind,value=str(value))
    input('base','float',m['baseWeight']);input('base_color','color3',','.join(map(str,m['baseColor'])))
    input('metalness','float',m['metalness']);input('specular','float',m['specular'])
    input('specular_color','color3',','.join(map(str,m.get('specularColor',[1.0,1.0,1.0]))))
    input('specular_roughness','float',m['roughness'])
    input('specular_IOR','float',m['specularIor'])
    input('transmission','float',m['transmission']);input('transmission_color','color3',','.join(map(str,m['transmissionColor'])))
    input('emission','float',m['emission']);input('emission_color','color3',','.join(map(str,m['emissionColor'])))
    input('coat','float',m['coat']);input('coat_roughness','float',m['coatRoughness']);input('coat_color','color3',','.join(map(str,m['coatColor'])))
    input('sheen','float',m['sheen']);input('sheen_roughness','float',m['sheenRoughness']);input('sheen_color','color3',','.join(map(str,m['sheenColor'])))
    input('subsurface','float',m['subsurface']);input('subsurface_color','color3',','.join(map(str,m['subsurfaceColor'])))
    input('subsurface_radius','color3',','.join(map(str,m['subsurfaceRadius'])))
    input('subsurface_scale','float',m['subsurfaceScale'])
    input('opacity','color3',','.join(map(str,m['opacity'] if isinstance(m['opacity'],list) else [m['opacity']]*3)))

    uv_element=None
    def get_uv_doc():
        nonlocal uv_element
        if uv_element is None:
            uv_element=ET.SubElement(root,'geompropvalue',name='UV_st',type='vector2')
            ET.SubElement(uv_element,'input',name='geomprop',type='string',value='st')
        return uv_element

    texture_slots=[
        ('baseColorTextureDependencyId','base_color','color3','srgb_texture'),
        ('roughnessTextureDependencyId','specular_roughness','float','lin_rec709'),
        ('metallicTextureDependencyId','metalness','float','lin_rec709'),
        ('emissionTextureDependencyId','emission_color','color3','srgb_texture'),
        ('opacityTextureDependencyId','opacity','color3','lin_rec709'),
        ('transmissionTextureDependencyId','transmission','float','lin_rec709'),
    ]
    for key,port,kind,cspace in texture_slots:
        if not m.get(key):continue
        get_uv_doc()
        name='Image_'+port
        image=ET.SubElement(root,'image',name=name,type=kind)
        ET.SubElement(image,'input',name='file',type='filename',value=texture_paths[key],colorspace=cspace)
        ET.SubElement(image,'input',name='texcoord',type='vector2',nodename='UV_st')
        existing=surface.find(f"input[@name='{port}']")
        if existing is not None:surface.remove(existing)
        ET.SubElement(surface,'input',name=port,type=kind,nodename=name)

    if m.get('normalTextureDependencyId'):
        get_uv_doc()
        n_img=ET.SubElement(root,'image',name='Image_normal',type='vector3')
        ET.SubElement(n_img,'input',name='file',type='filename',value=texture_paths['normalTextureDependencyId'],colorspace='lin_rec709')
        ET.SubElement(n_img,'input',name='texcoord',type='vector2',nodename='UV_st')
        normalmap=ET.SubElement(root,'normalmap',name='NormalMap',type='vector3')
        ET.SubElement(normalmap,'input',name='in',type='vector3',nodename='Image_normal')
        ET.SubElement(surface,'input',name='normal',type='vector3',nodename='NormalMap')

    elif m.get('bumpTextureDependencyId'):
        get_uv_doc()
        image = ET.SubElement(root, 'image', name='Image_bump', type='float')
        ET.SubElement(image, 'input', name='file', type='filename',
                      value=texture_paths['bumpTextureDependencyId'], colorspace='lin_rec709')
        ET.SubElement(image, 'input', name='texcoord', type='vector2', nodename='UV_st')
        bump = ET.SubElement(root, 'bump', name='Bump', type='vector3')
        ET.SubElement(bump, 'input', name='height', type='float', nodename='Image_bump')
        ET.SubElement(bump, 'input', name='scale', type='float', value=str(m.get('bumpScale', 0.002)))
        ET.SubElement(surface, 'input', name='normal', type='vector3', nodename='Bump')

    # Procedural nodes in Document
    def add_proc_doc(slot_name, port, is_color):
        proc=m.get(slot_name)
        if not proc or not isinstance(proc,dict) or proc.get('type') in (None,'none'):return
        ptype=proc['type'];kind='color3' if is_color else 'float'
        node_name=f'Procedural_{slot_name}'
        proc_node=ET.SubElement(root,ptype,name=node_name,type=kind)
        amp=proc.get('amplitude',1.0)
        if is_color:
            ET.SubElement(proc_node,'input',name='amplitude',type='vector3',value=f'{amp}, {amp}, {amp}')
        else:
            ET.SubElement(proc_node,'input',name='amplitude',type='float',value=str(amp))
        if '2d' in ptype:
            get_uv_doc()
            ET.SubElement(proc_node,'input',name='texcoord',type='vector2',nodename='UV_st')
        elif '3d' in ptype:
            pos_el=root.find("position[@name='Pos_object']")
            if pos_el is None:
                pos_el=ET.SubElement(root,'position',name='Pos_object',type='vector3')
                ET.SubElement(pos_el,'input',name='space',type='string',value='object')
            ET.SubElement(proc_node,'input',name='position',type='vector3',nodename='Pos_object')
        if ptype=='fractal3d':
            ET.SubElement(proc_node,'input',name='octaves',type='integer',value=str(int(proc.get('octaves',3))))
        existing=surface.find(f"input[@name='{port}']")
        if existing is not None:surface.remove(existing)
        ET.SubElement(surface,'input',name=port,type=kind,nodename=node_name)

    add_proc_doc('proceduralBaseColor','base_color',True)
    add_proc_doc('proceduralRoughness','specular_roughness',False)

    if request.get('proceduralGraph') and request.get('materialXNodeId'):
        procedural_mtlx = _procedural_mtlx()
        procedural = procedural_mtlx.substitute_procedural_inputs(
            request['proceduralGraph'], request.get('globalValues'), request.get('frame', 0.0))
        sub = procedural_mtlx.bind_texture_files(
            procedural_mtlx.collect_rule_subgraph(procedural, request['materialXNodeId'], request.get('ruleId')), files)
        if sub:
            def get_pos_doc():
                pos_el=root.find("position[@name='Pos_object']")
                if pos_el is None:
                    pos_el=ET.SubElement(root,'position',name='Pos_object',type='vector3')
                    ET.SubElement(pos_el,'input',name='space',type='string',value='object')
                return 'Pos_object'
            base_values={
                'base': m['baseWeight'], 'base_color': m['baseColor'], 'metalness': m['metalness'],
                'specular': m['specular'], 'specular_color': m.get('specularColor',[1.0,1.0,1.0]),
                'specular_roughness': m['roughness'], 'specular_IOR': m['specularIor'],
                'transmission': m['transmission'], 'transmission_color': m['transmissionColor'],
                'emission': m['emission'], 'emission_color': m['emissionColor'],
                'coat': m['coat'], 'coat_roughness': m['coatRoughness'], 'coat_color': m['coatColor'],
                'sheen': m['sheen'], 'sheen_roughness': m['sheenRoughness'], 'sheen_color': m['sheenColor'],
                'subsurface': m['subsurface'], 'subsurface_color': m['subsurfaceColor'],
                'subsurface_radius': m['subsurfaceRadius'], 'subsurface_scale': m['subsurfaceScale'],
                'opacity': [m['opacity']]*3 if not isinstance(m['opacity'],list) else m['opacity'],
            }
            procedural_mtlx.append_procedural_graph_xml(root,surface,sub,get_uv_doc,get_pos_doc,base_values)

    material=ET.SubElement(root,'surfacematerial',name=m['name'],type='material');ET.SubElement(material,'input',name='surfaceshader',type='surfaceshader',nodename='Surface')
    ET.indent(root);return {'document':ET.tostring(root,encoding='unicode'),'name':m['name'],'note':'Material only; USD branch bindings and PreviewSurface fallback remain in the evaluated USD graph.'}


def _compile_prim_path_query(query):
    import re

    if query.startswith('^') or query.endswith('$'):
        return re.compile(query).search
    if '*' in query:
        return re.compile('^' + re.escape(query).replace(r'\*', '.*') + '$').match
    needle = query.lower()
    return lambda path: needle in path.lower()


def apply_delete(stage, paths):
    import re
    from pxr import Sdf

    if not isinstance(paths, list) or len(paths) > 1000:
        raise ValueError('Invalid Delete targets')
    targets = set()
    queries = []
    for index, value in enumerate(paths, start=1):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Delete row {index} needs a prim path or search pattern')
        value = value.strip()
        if value.startswith('/') and '*' not in value and not value.endswith('$'):
            if len(value) > 4096 or not Sdf.Path.IsValidPathString(value):
                raise ValueError('Invalid Delete prim path: ' + value)
            path = Sdf.Path(value)
            if not path.IsAbsolutePath() or not path.IsPrimPath():
                raise ValueError('Delete needs absolute prim paths')
            prim = stage.GetPrimAtPath(path)
            if not prim:
                raise ValueError('Delete target not found: ' + value)
            if prim.IsInstanceProxy():
                raise ValueError('Cannot delete an instance-proxy child; select the instance root: ' + value)
            targets.add(path)
        else:
            if len(value) > 512:
                raise ValueError(f'Delete row {index} search pattern exceeds 512 characters')
            try:
                queries.append(_compile_prim_path_query(value))
            except re.error as error:
                raise ValueError(f'Delete row {index} regex: {error}') from None

    if queries:
        # Traversal includes instance roots and skips their read-only proxies.
        default_prim = stage.GetDefaultPrim()
        for prim in stage.Traverse():
            path = prim.GetPath()
            if prim != default_prim and any(match(str(path)) for match in queries):
                targets.add(path)
    # Deactivating a prim already removes its whole subtree.
    for path in sorted(targets):
        if not any(parent in targets for parent in path.GetPrefixes()[:-1]):
            stage.OverridePrim(path).SetActive(False)


def apply_restructure(stage, src_stage, rules):
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade
    import fnmatch
    if not isinstance(rules, list) or len(rules) > 512:
        raise ValueError('Invalid Restructure rules')
    if not src_stage:
        return

    src_xform_cache = UsdGeom.XformCache()
    dst_xform_cache = UsdGeom.XformCache()
    moved_pairs = []

    def _is_identity_matrix(mat):
        for r in range(4):
            for c in range(4):
                if abs(mat[r][c] - (1.0 if r == c else 0.0)) > 1e-7:
                    return False
        return True

    def _ensure_container(path, ctype):
        cur = Sdf.Path.absoluteRootPath
        for elem in path.MakeRelativePath(Sdf.Path.absoluteRootPath).pathString.split('/'):
            if not elem:
                continue
            cur = cur.AppendChild(elem)
            prim = stage.GetPrimAtPath(cur)
            if not prim or not prim.IsValid():
                if ctype == 'Xform':
                    UsdGeom.Xform.Define(stage, cur)
                else:
                    UsdGeom.Scope.Define(stage, cur)

    for rule in rules:
        if not isinstance(rule, dict) or not rule.get('enabled', True):
            continue
        query = str(rule.get('sourceQuery') or '').strip()
        target_parent_str = str(rule.get('targetParent') or '').strip()
        ctype = rule.get('containerType') or 'Scope'
        new_name = str(rule.get('newName') or '').strip()
        if not query or (not target_parent_str and not new_name):
            continue
        if target_parent_str:
            target_parent = Sdf.Path(target_parent_str)
            if not target_parent.IsAbsolutePath() or not target_parent.IsPrimPath():
                raise ValueError('Restructure targetParent must be an absolute prim path: ' + target_parent_str)
        else:
            target_parent = None

        matched = []
        if query.startswith('/') and '*' not in query and ',' not in query:
            p = src_stage.GetPrimAtPath(Sdf.Path(query))
            if p and p.IsValid() and not p.IsPseudoRoot() and not p.IsInstanceProxy():
                matched.append(p.GetPath())
        else:
            terms = [t.strip() for t in query.split(',') if t.strip()]
            for p in src_stage.Traverse():
                if p.IsPseudoRoot() or p.IsInstanceProxy():
                    continue
                pp = str(p.GetPath())
                if pp == '/Scene':
                    continue
                pn = p.GetName()
                ok = False
                for t in terms:
                    if '*' in t:
                        if fnmatch.fnmatchcase(pp.lower(), t.lower()) or fnmatch.fnmatchcase(pn.lower(), t.lower()):
                            ok = True
                            break
                    elif t.lower() in pp.lower() or t.lower() in pn.lower():
                        ok = True
                        break
                if ok:
                    matched.append(p.GetPath())

        if not matched:
            continue

        matched_set = set(matched)
        top_paths = [
            p for p in sorted(matched_set, key=lambda x: (str(x).count('/'), str(x)))
            if not any(anc != p and p.HasPrefix(anc) for anc in matched_set)
        ]

        if target_parent is not None:
            _ensure_container(target_parent, ctype)
        used_dst_paths = set()
        for src_path in top_paths:
            src_prim = src_stage.GetPrimAtPath(src_path)
            if not src_prim or not src_prim.IsValid():
                continue
            parent_for_dst = target_parent if target_parent is not None else src_path.GetParentPath()
            base_name = Tf.MakeValidIdentifier(new_name if (new_name and len(top_paths) == 1) else src_prim.GetName())
            dst_path = parent_for_dst.AppendChild(base_name)
            suffix = 2
            while dst_path in used_dst_paths or (dst_path != src_path and stage.GetPrimAtPath(dst_path).IsValid()):
                dst_path = parent_for_dst.AppendChild(f'{base_name}_{suffix}')
                suffix += 1
            if src_path == dst_path or dst_path.HasPrefix(src_path):
                continue
            used_dst_paths.add(dst_path)
            dst_prim = stage.DefinePrim(dst_path)
            dst_prim.GetReferences().AddReference(src_stage.GetRootLayer().identifier, src_path)
            src_parent = src_prim.GetParent()
            dst_parent = stage.GetPrimAtPath(parent_for_dst)
            src_xf = UsdGeom.Xformable(src_prim)
            resets_stack = bool(src_xf and src_xf.GetResetXformStack())
            if not resets_stack and src_parent and src_parent.IsValid() and not src_parent.IsPseudoRoot():
                src_parent_world = src_xform_cache.GetLocalToWorldTransform(src_parent)
                dst_parent_world = dst_xform_cache.GetLocalToWorldTransform(dst_parent) if (dst_parent and dst_parent.IsValid() and not dst_parent.IsPseudoRoot()) else Gf.Matrix4d(1.0)
                delta = src_parent_world * dst_parent_world.GetInverse()
                if not _is_identity_matrix(delta):
                    if not UsdGeom.Xformable(dst_prim):
                        UsdGeom.Xform.Define(stage, dst_path)
                    dst_xf = UsdGeom.Xformable(dst_prim)
                    existing_ops = list(dst_xf.GetOrderedXformOps())
                    existing_names = {op.GetName() for op in existing_ops}
                    op_suffix = 'restructureParent'
                    idx = 2
                    while f'xformOp:transform:{op_suffix}' in existing_names:
                        op_suffix = f'restructureParent{idx}'
                        idx += 1
                    parent_op = dst_xf.AddTransformOp(opSuffix=op_suffix)
                    parent_op.Set(delta)
                    dst_xf.SetXformOpOrder([parent_op] + existing_ops)
            stage.OverridePrim(src_path).SetActive(False)
            moved_pairs.append((src_path, dst_path))

    if moved_pairs:
        def _remap_target(target_path):
            for old_src, new_dst in moved_pairs:
                if target_path == old_src or target_path.HasPrefix(old_src):
                    return target_path.ReplacePrefix(old_src, new_dst)
            return target_path

        for src_path, dst_path in moved_pairs:
            src_prim = src_stage.GetPrimAtPath(src_path)
            dst_prim = stage.GetPrimAtPath(dst_path)
            if not src_prim or not src_prim.IsValid() or not dst_prim or not dst_prim.IsValid():
                continue
            # Preserve ancestor-inherited material binding if dst_prim lost it on reparenting
            src_bound, _ = UsdShade.MaterialBindingAPI(src_prim).ComputeBoundMaterial()
            dst_bound, _ = UsdShade.MaterialBindingAPI(dst_prim).ComputeBoundMaterial()
            if src_bound and src_bound.GetPrim().IsValid() and (not dst_bound or not dst_bound.GetPrim().IsValid()):
                remapped = _remap_target(src_bound.GetPath())
                mat_prim = stage.GetPrimAtPath(remapped)
                if mat_prim and mat_prim.IsValid():
                    UsdShade.MaterialBindingAPI.Apply(dst_prim).Bind(UsdShade.Material(mat_prim))
            # Re-author direct material:binding* relationships whose targets were outside src_path
            for p in Usd.PrimRange(src_prim):
                if p.IsInstanceProxy():
                    continue
                for rel in p.GetRelationships():
                    rname = rel.GetName()
                    if rname != 'material:binding' and not rname.startswith('material:binding:'):
                        continue
                    targets = rel.GetTargets()
                    if not targets:
                        continue
                    if not any(not (t == src_path or t.HasPrefix(src_path)) for t in targets):
                        continue
                    dst_subpath = p.GetPath().ReplacePrefix(src_path, dst_path)
                    dst_subprim = stage.GetPrimAtPath(dst_subpath)
                    if not dst_subprim or not dst_subprim.IsValid() or dst_subprim.IsInstanceProxy():
                        continue
                    UsdShade.MaterialBindingAPI.Apply(dst_subprim)
                    dst_subprim.CreateRelationship(rname).SetTargets([_remap_target(t) for t in targets])


def graph_input_revision(graph,alive):
    from pxr import Usd,UsdUtils
    paths = {d['path'] for d in graph.get('dependencies', [])}
    for value in alive:
        if not isinstance(value, Usd.Stage):
            continue
        for layer in value.GetUsedLayers():
            if layer.realPath:
                paths.add(layer.realPath)
    for path in list(paths):
        if os.path.isfile(path) and path.lower().endswith(('.usd', '.usda', '.usdc', '.usdz')):
            layers, assets, missing = UsdUtils.ComputeAllDependencies(path)
            paths.update(layer.realPath for layer in layers if layer.realPath)
            paths.update(assets)
            paths.update(missing)
    revisions = []
    for path in sorted(paths):
        try:
            metadata = os.stat(path)
            revision = [asset_key(path), metadata.st_size, metadata.st_mtime_ns]
        except OSError:
            revision = [asset_key(path), 'missing']
        revisions.append(revision)
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return digest(revisions)


def materialx_rule_selection(stage,rules):
    from pxr import Usd,UsdGeom,UsdShade
    import re
    if not isinstance(rules,list) or len(rules)>256:raise ValueError('MaterialX supports up to 256 rules')
    has_active_rule=any(r.get('enabled',True) and r.get('query') for r in rules if isinstance(r,dict))
    candidate_infos=[]
    if has_active_rule:
        for p in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not (p.IsInstance() or p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.Subset)):
                continue
            path=str(p.GetPath())
            bound=UsdShade.MaterialBindingAPI(p).GetDirectBinding().GetMaterial()
            mname=bound.GetPrim().GetName() if bound else ''
            mpath=str(bound.GetPath()) if bound else ''
            candidate_infos.append((path, path.casefold(), mname, mname.casefold(), mpath, mpath.casefold(), p.IsInstanceProxy()))
    selected={};stats=[]
    for index,rule in enumerate(rules):
        query=rule.get('query','');mode=rule.get('searchType')
        if not isinstance(query,str) or len(query)>512 or mode not in ('simple','regex'):raise ValueError('Invalid MaterialX search rule')
        pattern=None
        if mode=='regex':
            try:pattern=re.compile(query)
            except re.error as error:raise ValueError('MaterialX row '+str(index+1)+' regex: '+str(error))
        paths=[];proxies=0;proxy_paths=[]
        if rule.get('enabled',True) and query:
            terms=[t.strip().casefold() for t in query.split(',') if t.strip()] if mode!='regex' else None
            for path, path_cf, mname, mname_cf, mpath, mpath_cf, is_proxy in candidate_infos:
                if mode=='regex':
                    matched=bool(pattern.search(path) or (mname and pattern.search(mname)) or (mpath and pattern.search(mpath)))
                    matching_q=''
                else:
                    matched=False
                    matching_q=''
                    for q in terms:
                        if q=='*' or q in path_cf or (mname_cf and q in mname_cf) or (mpath_cf and q in mpath_cf):
                            matched=True
                            matching_q=q
                            break
                if not matched:continue
                if is_proxy:
                    proxies+=1
                    proxy_paths.append(path)
                    continue
                display_path=f"{path} (material: {mname})" if (mode!='regex' and matching_q and mname and matching_q in mname_cf and matching_q not in path_cf) else path
                paths.append(display_path);selected[path]=index
        stats.append({'id':rule.get('id'),'matched':len(paths),'instanceProxyMatches':proxies,'paths':paths[:200],'proxyPaths':proxy_paths[:50]})
    for index,row in enumerate(stats):row['effective']=sum(owner==index for owner in selected.values())
    return selected,stats


def _correct_connected_base_color(stage, clone_path, shader, is_preview, gain):
    from pxr import Gf, Sdf, UsdShade

    color = shader.GetInput('diffuseColor' if is_preview else 'base_color')
    sources = color.GetConnectedSources()[0] if color else []
    if len(sources) != 1:
        return
    source = sources[0]
    suffix = hashlib.sha256(str(shader.GetPath()).encode()).hexdigest()[:12]
    if not is_preview:
        if color.GetTypeName() != Sdf.ValueTypeNames.Color3f:
            return
        multiply = UsdShade.Shader.Define(stage, clone_path.AppendChild('BaseColorGain_' + suffix))
        multiply.CreateIdAttr('ND_multiply_color3')
        multiply.CreateInput('in1', Sdf.ValueTypeNames.Color3f).GetAttr().SetConnections(color.GetAttr().GetConnections())
        multiply.CreateInput('in2', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*gain))
        color.ConnectToSource(multiply.CreateOutput('out', Sdf.ValueTypeNames.Color3f))
        return

    # UsdPreviewSurface can tint a direct UV texture using its scale and bias.
    # Give the corrected base colour its own texture node so channels sharing
    # the original sampler keep their original values.
    texture = UsdShade.Shader(source.source.GetPrim())
    if not texture or texture.GetIdAttr().Get() != 'UsdUVTexture' or source.sourceName != 'rgb':
        return
    scale, bias = texture.GetInput('scale'), texture.GetInput('bias')
    if any(port and port.HasConnectedSource() for port in (scale, bias)):
        return
    factors = (*gain, 1.0)
    adjusted = UsdShade.Shader.Define(stage, clone_path.AppendChild('BaseColorTexture_' + suffix))
    adjusted.GetPrim().GetReferences().AddInternalReference(texture.GetPath())
    for port in texture.GetInputs():
        connections = port.GetAttr().GetConnections()
        if connections:
            adjusted.CreateInput(port.GetBaseName(), port.GetTypeName()).GetAttr().SetConnections(connections)
    for name, port, fallback in (('scale', scale, 1.0), ('bias', bias, 0.0)):
        original = port.Get() if port else None
        original = original if original is not None else (fallback,) * 4
        adjusted.CreateInput(name, Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(*(value * factor for value, factor in zip(original, factors)))
        )
    color.ConnectToSource(adjusted.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))


def _apply_material_param_overrides(stage, targets, mat_settings, override_params, override_id, correction=None, files=None):
    if not override_params and correction is None:
        return
    gain = None
    if correction is not None:
        stops = float(correction['exposure'])
        tint = tuple(float(value) for value in correction['tint'])
        if not -10 <= stops <= 10 or len(tint) != 3 or any(not 0 <= value <= 1 for value in tint):
            raise ValueError('Invalid base colour correction')
        gain = tuple(value * (2.0 ** stops) for value in tint)
        override_params = [key for key in override_params if key != 'baseColor']
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    # Map MaterialXSettings keys -> (MaterialX input, UsdPreviewSurface input, Sdf.ValueTypeName, is_color)
    PARAM_MAP = {
        'baseColor': ('base_color', 'diffuseColor', Sdf.ValueTypeNames.Color3f, True),
        'roughness': ('specular_roughness', 'roughness', Sdf.ValueTypeNames.Float, False),
        'metalness': ('metalness', 'metallic', Sdf.ValueTypeNames.Float, False),
        'specular': ('specular', None, Sdf.ValueTypeNames.Float, False),
        'specularColor': ('specular_color', 'specularColor', Sdf.ValueTypeNames.Color3f, True),
        'specularIor': ('specular_IOR', 'ior', Sdf.ValueTypeNames.Float, False),
        'ior': ('specular_IOR', 'ior', Sdf.ValueTypeNames.Float, False),
        'opacity': ('opacity', 'opacity', Sdf.ValueTypeNames.Float, False),
        'coat': ('coat', 'clearcoat', Sdf.ValueTypeNames.Float, False),
        'coatColor': ('coat_color', None, Sdf.ValueTypeNames.Color3f, True),
        'coatRoughness': ('coat_roughness', 'clearcoatRoughness', Sdf.ValueTypeNames.Float, False),
        'sheen': ('sheen', None, Sdf.ValueTypeNames.Float, False),
        'sheenColor': ('sheen_color', None, Sdf.ValueTypeNames.Color3f, True),
        'sheenRoughness': ('sheen_roughness', None, Sdf.ValueTypeNames.Float, False),
        'transmission': ('transmission', None, Sdf.ValueTypeNames.Float, False),
        'transmissionColor': ('transmission_color', None, Sdf.ValueTypeNames.Color3f, True),
        'subsurface': ('subsurface', None, Sdf.ValueTypeNames.Float, False),
        'subsurfaceColor': ('subsurface_color', None, Sdf.ValueTypeNames.Color3f, True),
        'subsurfaceScale': ('subsurface_scale', None, Sdf.ValueTypeNames.Float, False),
        'subsurfaceRadius': ('subsurface_radius', None, Sdf.ValueTypeNames.Color3f, True),
        'emission': ('emission', None, Sdf.ValueTypeNames.Float, False),
        'emissionColor': ('emission_color', 'emissiveColor', Sdf.ValueTypeNames.Color3f, True),
    }
    purposes = (UsdShade.Tokens.allPurpose, UsdShade.Tokens.full, UsdShade.Tokens.preview)
    overrides = {}
    bindings = []
    for path in targets:
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or prim.IsInstanceProxy():
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        for purpose in purposes:
            mat, binding_rel = binding.ComputeBoundMaterial(materialPurpose=purpose)
            bind_stronger = False
            if not mat and prim.IsInstance() and prim.GetName() == 'Instance' and '/Instancer_' in str(prim.GetPath()):
                proto = prim.GetPrototype()
                is_native_instanced = bool(
                    prim.GetCustomDataByKey('sublayer:nativeInstanced')
                    or (proto and (
                        proto.GetCustomDataByKey('sublayer:nativeInstanced')
                        or any(c.IsInstance() for c in Usd.PrimRange(proto) if c != proto)
                    ))
                )
                if not is_native_instanced:
                    proto_mats = {}
                    for desc in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                        if desc.IsA(UsdGeom.Gprim):
                            dm, _ = UsdShade.MaterialBindingAPI(desc).ComputeBoundMaterial(materialPurpose=purpose)
                            if dm and dm.GetPrim().IsValid():
                                proto_mats[dm.GetPath()] = dm
                                if len(proto_mats) > 1:
                                    break
                    if len(proto_mats) == 1:
                        mat = next(iter(proto_mats.values()))
                        binding_rel = None
                        bind_stronger = True
            if mat:
                bindings.append((prim, purpose, mat, binding_rel, bind_stronger))

    for prim, purpose, mat, binding_rel, bind_stronger in bindings:
        source_path = mat.GetPath()
        mat_prim = mat.GetPrim()
        ref_spec = None
        if mat_prim.IsInstanceProxy():
            proto_prim = mat_prim.GetPrimInPrototype()
            stack = proto_prim.GetPrimStack() if proto_prim and proto_prim.IsValid() else []
            if stack:
                ref_spec = stack[0]
        cache_key = (ref_spec.layer.identifier, str(ref_spec.path)) if ref_spec is not None else str(source_path)
        if cache_key not in overrides:
            shaders = []
            for p in Usd.PrimRange(mat_prim, Usd.TraverseInstanceProxies()):
                if not p.IsA(UsdShade.Shader):
                    continue
                shader = UsdShade.Shader(p)
                sid = str(shader.GetIdAttr().Get() or '')
                is_preview = sid == 'UsdPreviewSurface'
                if not is_preview and 'standard_surface' not in sid:
                    continue
                color = shader.GetInput('diffuseColor' if is_preview else 'base_color')
                has_tex_override = any(
                    key in ('baseColorTextureDependencyId', 'roughnessTextureDependencyId', 'metallicTextureDependencyId', 'normalTextureDependencyId')
                    and mat_settings.get(key)
                    and (files or {}).get(mat_settings.get(key))
                    for key in override_params
                )
                if (gain is not None and color and color.HasConnectedSource()) or has_tex_override or any(key in mat_settings and key in PARAM_MAP and
                       PARAM_MAP[key][1 if is_preview else 0] for key in override_params):
                    shaders.append((p.GetPath().MakeRelativePath(source_path), is_preview))
            overrides[cache_key] = None
            if not shaders:
                continue

            # Reference only the material subtree. This preserves untouched shader
            # connections and asset provenance while giving this rule its own inputs.
            token = hashlib.sha256(repr((override_id, cache_key)).encode()).hexdigest()[:16]
            clone_path = Sdf.Path('/Scene/_OrchFlowMaterialOverrides').AppendChild('Override_' + token)
            clone = UsdShade.Material.Define(stage, clone_path)
            if ref_spec is not None:
                clone.GetPrim().GetReferences().AddReference(ref_spec.layer.identifier, ref_spec.path)
            else:
                clone.GetPrim().GetReferences().AddInternalReference(source_path)
            overrides[cache_key] = clone
            for relative_path, is_preview in shaders:
                shader = UsdShade.Shader(stage.GetPrimAtPath(clone_path.AppendPath(relative_path)))
                if gain is not None:
                    _correct_connected_base_color(stage, clone_path, shader, is_preview, gain)
                for key in override_params:
                    spec = PARAM_MAP.get(key)
                    if not spec or key not in mat_settings:
                        continue
                    mtlx_name, prev_name, vtype, is_color = spec
                    inp_name = prev_name if is_preview else mtlx_name
                    if not inp_name:
                        continue
                    val = mat_settings[key]
                    existing = shader.GetInput(inp_name)
                    target_type = existing.GetTypeName() if existing else vtype
                    if not is_preview and inp_name == 'opacity' and not existing:
                        target_type = Sdf.ValueTypeNames.Color3f
                    inp = existing if existing else shader.CreateInput(inp_name, target_type)
                    was_connected = inp.HasConnectedSource()
                    if target_type == Sdf.ValueTypeNames.Color3f:
                        if isinstance(val, (list, tuple)) and len(val) >= 3:
                            c0, c1, c2 = float(val[0]), float(val[1]), float(val[2])
                            if inp_name == 'subsurface_radius':
                                c0, c1, c2 = max(0.005, c0), max(0.005, c1), max(0.005, c2)
                            resolved_val = Gf.Vec3f(c0, c1, c2)
                        else:
                            fv = float(val)
                            if inp_name == 'subsurface_radius':
                                fv = max(0.005, fv)
                            resolved_val = Gf.Vec3f(fv, fv, fv)
                    else:
                        fv = float(val[0]) if isinstance(val, (list, tuple)) else float(val)
                        if inp_name == 'subsurface_scale':
                            fv = max(1e-4, fv)
                        resolved_val = fv

                    if was_connected and not is_preview:
                        # Replace the upstream texture connection with a MaterialX constant node
                        # so both Storm and Omniverse RTX incremental material deltas apply in ~1-2s
                        # without needing a full stage rebuild to clear weaker-layer connections.
                        const_shader = UsdShade.Shader.Define(stage, clone_path.AppendChild(f'OverrideConst_{inp_name}'))
                        if target_type == Sdf.ValueTypeNames.Color3f:
                            const_shader.CreateIdAttr('ND_constant_color3')
                            const_shader.CreateInput('value', Sdf.ValueTypeNames.Color3f).Set(resolved_val)
                            const_out = const_shader.CreateOutput('out', Sdf.ValueTypeNames.Color3f)
                        else:
                            const_shader.CreateIdAttr('ND_constant_float')
                            const_shader.CreateInput('value', Sdf.ValueTypeNames.Float).Set(resolved_val)
                            const_out = const_shader.CreateOutput('out', Sdf.ValueTypeNames.Float)
                        inp.ConnectToSource(const_out)
                    else:
                        if was_connected:
                            inp.GetAttr().SetConnections([])
                        inp.Set(resolved_val)

                # Per-slot texture map overrides (each texture channel can be overridden individually)
                TEXTURE_MAP = {
                    'baseColorTextureDependencyId': ('base_color', 'diffuseColor', 'color3', 'sRGB'),
                    'roughnessTextureDependencyId': ('specular_roughness', 'roughness', 'float', 'raw'),
                    'metallicTextureDependencyId': ('metalness', 'metallic', 'float', 'raw'),
                    'normalTextureDependencyId': ('normal', 'normal', 'normal', 'raw'),
                }
                for tex_key in override_params:
                    if tex_key not in TEXTURE_MAP:
                        continue
                    dep_id = mat_settings.get(tex_key)
                    tex_path = (files or {}).get(dep_id) if dep_id else None
                    if not tex_path:
                        continue
                    tex_path = _resolve_live_texture_path(tex_path)
                    mtlx_inp, prev_inp, tex_kind, color_space = TEXTURE_MAP[tex_key]
                    if is_preview:
                        reader = UsdShade.Shader.Define(stage, clone_path.AppendChild('OverrideUVReader'))
                        reader.CreateIdAttr('UsdPrimvarReader_float2')
                        reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
                        uv_out = reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
                        tex_sh = UsdShade.Shader.Define(stage, clone_path.AppendChild(f'OverridePrevTex_{prev_inp}'))
                        tex_sh.CreateIdAttr('UsdUVTexture')
                        tex_sh.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_path))
                        tex_sh.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(color_space)
                        tex_sh.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
                        if tex_kind == 'color3':
                            t_out = tex_sh.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
                            shader.CreateInput(prev_inp, Sdf.ValueTypeNames.Color3f).ConnectToSource(t_out)
                        elif tex_kind == 'normal':
                            tex_sh.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
                            tex_sh.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
                            t_out = tex_sh.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
                            shader.CreateInput(prev_inp, Sdf.ValueTypeNames.Normal3f).ConnectToSource(t_out)
                        else:
                            t_out = tex_sh.CreateOutput('r', Sdf.ValueTypeNames.Float)
                            shader.CreateInput(prev_inp, Sdf.ValueTypeNames.Float).ConnectToSource(t_out)
                    else:
                        existing_in = shader.GetInput(mtlx_inp)
                        if existing_in and existing_in.HasConnectedSource():
                            src_info = existing_in.GetConnectedSource()
                            if src_info and src_info[0]:
                                src_sh = UsdShade.Shader(src_info[0].GetPrim())
                                src_id = str(src_sh.GetIdAttr().Get() or '')
                                # Follow 1-hop converter (e.g. ND_convert_color4_color3 -> ND_image_color4)
                                if src_id.startswith('ND_convert_') and src_sh.GetInput('in') and src_sh.GetInput('in').HasConnectedSource():
                                    up_info = src_sh.GetInput('in').GetConnectedSource()
                                    if up_info and up_info[0]:
                                        src_sh = UsdShade.Shader(up_info[0].GetPrim())
                                        src_id = str(src_sh.GetIdAttr().Get() or '')
                                if src_id.startswith('ND_image_') and src_sh.GetInput('file'):
                                    src_sh.GetInput('file').Set(Sdf.AssetPath(tex_path))
                                    continue
                        uv_sh = UsdShade.Shader.Define(stage, clone_path.AppendChild('OverrideMtlxUV'))
                        uv_sh.CreateIdAttr('ND_geompropvalue_vector2')
                        uv_sh.CreateInput('geomprop', Sdf.ValueTypeNames.String).Set('st')
                        mtlx_uv_out = uv_sh.CreateOutput('out', Sdf.ValueTypeNames.Float2)
                        tex_sh = UsdShade.Shader.Define(stage, clone_path.AppendChild(f'OverrideTex_{mtlx_inp}'))
                        file_in = tex_sh.CreateInput('file', Sdf.ValueTypeNames.Asset)
                        file_in.Set(Sdf.AssetPath(tex_path))
                        file_in.GetAttr().SetColorSpace('srgb_texture' if color_space == 'sRGB' else color_space)
                        tex_sh.CreateInput('texcoord', Sdf.ValueTypeNames.Float2).ConnectToSource(mtlx_uv_out)
                        if tex_kind == 'color3':
                            if _image_is_rgba(tex_path):
                                tex_sh.CreateIdAttr('ND_image_color4')
                                rgba_out = tex_sh.CreateOutput('out', Sdf.ValueTypeNames.Color4f)
                                conv_sh = UsdShade.Shader.Define(stage, clone_path.AppendChild(f'OverrideTexRGB_{mtlx_inp}'))
                                conv_sh.CreateIdAttr('ND_convert_color4_color3')
                                conv_sh.CreateInput('in', Sdf.ValueTypeNames.Color4f).ConnectToSource(rgba_out)
                                t_out = conv_sh.CreateOutput('out', Sdf.ValueTypeNames.Color3f)
                            else:
                                tex_sh.CreateIdAttr('ND_image_color3')
                                t_out = tex_sh.CreateOutput('out', Sdf.ValueTypeNames.Color3f)
                            shader.CreateInput(mtlx_inp, Sdf.ValueTypeNames.Color3f).ConnectToSource(t_out)
                        elif tex_kind == 'normal':
                            tex_sh.CreateIdAttr('ND_image_vector3')
                            t_out = tex_sh.CreateOutput('out', Sdf.ValueTypeNames.Float3)
                            nmap = UsdShade.Shader.Define(stage, clone_path.AppendChild(f'OverrideNormalMap_{mtlx_inp}'))
                            nmap.CreateIdAttr('ND_normalmap_float')
                            nmap.CreateInput('in', Sdf.ValueTypeNames.Float3).ConnectToSource(t_out)
                            nmap.CreateInput('space', Sdf.ValueTypeNames.String).Set('tangent')
                            nmap.CreateInput('scale', Sdf.ValueTypeNames.Float).Set(1.0)
                            n_out = nmap.CreateOutput('out', Sdf.ValueTypeNames.Float3)
                            shader.CreateInput(mtlx_inp, Sdf.ValueTypeNames.Float3).ConnectToSource(n_out)
                        else:
                            tex_sh.CreateIdAttr('ND_image_float')
                            t_out = tex_sh.CreateOutput('out', Sdf.ValueTypeNames.Float)
                            shader.CreateInput(mtlx_inp, Sdf.ValueTypeNames.Float).ConnectToSource(t_out)
        clone = overrides[cache_key]
        if clone:
            if (
                binding_rel
                and binding_rel.IsValid()
                and binding_rel.GetPrim().GetPath() != prim.GetPath()
                and not binding_rel.GetPrim().IsInstanceProxy()
                and UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(binding_rel) == UsdShade.Tokens.strongerThanDescendants
            ):
                UsdShade.MaterialBindingAPI.SetMaterialBindingStrength(
                    binding_rel, UsdShade.Tokens.weakerThanDescendants
                )
            strength = UsdShade.Tokens.strongerThanDescendants if bind_stronger else UsdShade.Tokens.weakerThanDescendants
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                clone, bindingStrength=strength, materialPurpose=purpose)


def author_materialx_rules(stage,node,files,procedural_graph=None,selected_override=None,selected_out=None):
    from pxr import Sdf, UsdShade

    procedural_mtlx = _procedural_mtlx()
    rules=node.get('materialXRules')
    if rules is None:
        sub=procedural_mtlx.collect_rule_subgraph(procedural_graph,node.get('id'),None)
        return author_materialx(stage,node.get('materialX') or {},files,procedural_subgraph=sub)
    if selected_override is not None:
        selected,stats=selected_override,[]
    else:
        selected,stats=materialx_rule_selection(stage,rules)
    if selected_out is not None:
        selected_out.clear()
        selected_out.update(selected)
    targets_by_rule = {}
    ancestors_with_matches = set()
    for path, owner in selected.items():
        targets_by_rule.setdefault(owner, []).append(path)
        # Walk each matched prim's namespace once. Ancestor bindings must yield
        # to another matched descendant, even when a different rule owns it.
        for prefix in Sdf.Path(path).GetPrefixes()[:-1]:
            ancestor = str(prefix)
            if ancestor in selected:
                ancestors_with_matches.add(ancestor)
    for index,rule in enumerate(rules):
        targets=targets_by_rule.get(index, [])
        if targets:
            if rule.get('mode') == 'override':
                _apply_material_param_overrides(stage, targets, rule.get('material') or {}, rule.get('overrideParams') or [],
                                                (node.get('id'), rule.get('id'), index), rule.get('baseColorCorrection'), files=files)
                continue
            sub=procedural_mtlx.collect_rule_subgraph(procedural_graph,node.get('id'),rule.get('id'))
            material=author_materialx(stage,{**rule['material'],'bindingTargets':targets},files,procedural_subgraph=sub)
            for path in targets:
                if path in ancestors_with_matches:
                    for purpose in (UsdShade.Tokens.allPurpose,UsdShade.Tokens.full,UsdShade.Tokens.preview):
                        UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).Bind(material,bindingStrength=UsdShade.Tokens.weakerThanDescendants,materialPurpose=purpose)
    return stats


def globalskin_matches(request, stage=None):
    from pxr import UsdShade
    from globalskin_node import globalskin_targets, globalskin_material_scope, resolve_globalskin_textures_dir
    graph = request['graph']
    target = graph['targetNodeId']
    node = next(n for n in graph['nodes'] if n['id'] == target)
    if node['operation'] != 'globalskin':
        raise ValueError('Choose a GlobalSkin node')
    cfg = node.get('globalSkin') or {}
    textures = resolve_globalskin_textures_dir(cfg.get('pluginFolder', ''))
    if not any(e['target'] == target for e in graph['edges']):
        return {'connected': False, 'texturesReady': bool(textures), 'matches': []}
    if stage is None:
        stage, alive, _ = compile_graph(graph, frame=request.get('frame', 0.0))
    scope = globalskin_material_scope(target)
    matches = []
    for prim, slot in globalskin_targets(stage, cfg):
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        bound = bool(material and material.GetPath().HasPrefix(scope))
        matches.append({'path': str(prim.GetPath()), 'slot': slot,
                        'bound': bound, 'instanceProxy': prim.IsInstanceProxy()})
    return {'connected': True, 'texturesReady': bool(textures), 'matches': matches}


def materialx_rule_matches(request):
    graph=request['graph'];target=graph['targetNodeId']
    node=next(n for n in graph['nodes'] if n['id']==target)
    if node['operation']!='materialx':raise ValueError('Choose a MaterialX node')
    input_graph={**graph,'nodes':[{**n,'operation':'assetOverride','assetOverrides':[]} if n['id']==target else n for n in graph['nodes']]}
    stage,alive,_=compile_graph(input_graph,reload=bool(request.get('reload',False)), frame=request.get('frame', 0.0))
    rules=node.get('materialXRules',[])
    files={d['id']:d['path'] for d in graph['dependencies']}
    for rule in rules:materialx_settings({**rule['material'],'bindingTargets':rule['material'].get('bindingTargets') or ['*']},files)
    _,rows=materialx_rule_selection(stage,rules)
    return {'rows':rows,'note':'Last matching row wins. Instance-proxy descendants are skipped; target their instance root.'}


def asset_override_inputs(request):
    """Discover external USD and asset paths arriving at an Asset Override node."""
    from pxr import Sdf, UsdUtils
    graph = request['graph']
    if isinstance(graph, str):
        graph = json.loads(graph)
    target = graph['targetNodeId']
    node = next((n for n in graph.get('nodes', []) if n['id'] == target), None)
    if not node or node.get('operation') != 'assetOverride':
        raise ValueError('Choose an Asset Override node')
    if not any(e.get('target') == target for e in graph.get('edges', [])):
        return {'files': []}
    input_graph = {
        **graph,
        'nodes': [
            {**n, 'assetOverrides': []} if n['id'] == target else n
            for n in graph.get('nodes', [])
        ],
    }
    stage, alive, _ = compile_graph(input_graph, reload=bool(request.get('reload', False)))
    layers = {layer.identifier: layer for layer in stage.GetUsedLayers()}
    pending = list(layers.values())
    while pending:
        owner = pending.pop()
        for path in owner.GetCompositionAssetDependencies():
            if not path or path.startswith('anon:'):
                continue
            child = Sdf.Layer.FindOrOpen(Sdf.ComputeAssetPathRelativeToLayer(owner, path))
            if child and child.identifier not in layers:
                layers[child.identifier] = child
                pending.append(child)
    from smoke_volume import cache_root
    generated_smoke_root = asset_key(str(cache_root())) + os.sep
    discovered = {}
    for layer in layers.values():
        origins = json.loads(layer.customLayerData.get('orchflowAssetOrigins', '{}'))
        probe, _ = asset_override_probe(layer)
        def inspect(path):
            if not path or path.startswith('anon:'):
                return path
            anchored = Sdf.ComputeAssetPathRelativeToLayer(layer, path)
            if not anchored or anchored.startswith('anon:'):
                return path
            original = origins.get(asset_key(anchored), anchored)
            if not original or original.startswith('anon:'):
                return path
            key = asset_key(original)
            if key.startswith(generated_smoke_root):
                return path
            if key not in discovered:
                kind = 'usd' if os.path.splitext(original)[1].lower() in ('.usd', '.usda', '.usdc', '.usdz') else 'asset'
                discovered[key] = {'path': original, 'kind': kind}
            return path
        UsdUtils.ModifyAssetPaths(probe, inspect)
    return {'files': list(discovered.values())}


def compose_material_binding_node(inputs, node):
    from pxr import Sdf, Usd, UsdGeom, UsdShade
    keepalive = []
    if len(inputs) == 1:
        upstream = inputs[0][1]
        overlay = Sdf.Layer.CreateAnonymous('material_bind.usda')
        overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
        stage = Usd.Stage.Open(overlay)
        inherit_stage_metrics(stage, upstream)
        stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
        keepalive.extend([upstream, overlay, stage])
    else:
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, '/Scene')
        stage.SetDefaultPrim(root.GetPrim())
        inherit_stage_metrics(stage, inputs[0][1])
        stage.SetStartTimeCode(min(s.GetStartTimeCode() for _, s in inputs))
        stage.SetEndTimeCode(max(s.GetEndTimeCode() for _, s in inputs))
        keepalive.append(stage)

        geo_inputs = [inp for inp in inputs if not inp[0].endswith('_materials')]
        mat_inputs = [inp for inp in inputs if inp[0].endswith('_materials')]
        if not geo_inputs:
            geo_inputs = [inputs[0]]
            mat_inputs = inputs[1:]
        elif not mat_inputs and len(inputs) > 1:
            mat_inputs = [inputs[1]]

        geo_stage = geo_inputs[0][1]
        root_prim = stage.GetDefaultPrim()
        # A material-only input must not replace the geometry's SkelRoot type.
        # USD imaging and Pose require that root to populate the skinning cache.
        if geo_stage.GetDefaultPrim().GetTypeName() == 'SkelRoot':
            root_prim.SetTypeName('SkelRoot')
        inherit_stage_metrics(stage, geo_stage)
        root_prim.GetReferences().AddReference(geo_stage.GetRootLayer().identifier, geo_stage.GetDefaultPrim().GetPath())
        keepalive.append(geo_stage)

        if mat_inputs:
            UsdGeom.Scope.Define(stage, '/Materials')
        for edge_id, mat_stage in mat_inputs:
            name = 'MatLib_' + hashlib.sha256(edge_id.encode()).hexdigest()[:8]
            mat_container = stage.OverridePrim('/Materials/' + name)
            mat_container.GetReferences().AddReference(mat_stage.GetRootLayer().identifier, mat_stage.GetDefaultPrim().GetPath())
            keepalive.append(mat_stage)

    apply_material_bindings(stage, node.get('materialBindings', []))
    return stage, keepalive


def apply_material_bindings(stage, bindings):
    from pxr import Sdf, Usd, UsdGeom, UsdShade
    if not isinstance(bindings, list):
        return
    candidates = [p for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.IsInstance() or p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.Subset)]
    material_overrides = {}
    for binding in bindings:
        if not binding.get('enabled', True):
            continue
        target_query = binding.get('targetQuery', '').strip()
        mat_path_str = binding.get('materialPath', '').strip()
        strength_str = binding.get('strength', 'strongerThanDescendants')
        if not target_query or not mat_path_str:
            continue

        mat_prim = None
        for p in stage.Traverse():
            if p.IsA(UsdShade.Material):
                if str(p.GetPath()) == mat_path_str or str(p.GetPath()).endswith(mat_path_str) or p.GetName() == mat_path_str.lstrip('/'):
                    mat_prim = p
                    break
        if not mat_prim:
            mat_prim = stage.GetPrimAtPath(Sdf.Path(mat_path_str))
        if not mat_prim or not mat_prim.IsValid():
            continue
        material = UsdShade.Material(mat_prim)
        overrides = binding.get('shaderInputs') or {}
        if overrides:
            path = str(mat_prim.GetPath())
            previous = material_overrides.setdefault(path, overrides)
            if previous != overrides:
                raise ValueError(f'Conflicting shader inputs for {path}')
            shader, _, _ = material.ComputeSurfaceSource('mdl')
            if not shader:
                raise ValueError(f'No MDL surface shader for {path}')
            for name, value in overrides.items():
                input_attr = shader.GetInput(name)
                value_type = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else Sdf.ValueTypeNames.Float
                if input_attr and input_attr.GetTypeName() != value_type:
                    raise ValueError(f'Shader input type mismatch for {path}: {name}')
                if not input_attr:
                    input_attr = shader.CreateInput(name, value_type)
                if not input_attr.Set(value):
                    raise ValueError(f'Could not override {path}: {name}')

        strength = UsdShade.Tokens.strongerThanDescendants if strength_str == 'strongerThanDescendants' else UsdShade.Tokens.weakerThanDescendants

        matches_target = _compile_prim_path_query(target_query)
        for prim in candidates:
            if not prim.IsInstanceProxy() and matches_target(str(prim.GetPath())):
                binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
                binding_api.Bind(material, bindingStrength=strength)


def decompose_camera_transform(matrix, stage=None, time_code=None):
    from pxr import Gf, Usd, UsdGeom
    local_matrix = matrix
    if stage is not None:
        scene_prim = stage.GetPrimAtPath('/Scene')
        if scene_prim and scene_prim.IsValid():
            tc = time_code if time_code is not None else Usd.TimeCode.Default()
            scene_xf = UsdGeom.XformCache(tc).GetLocalToWorldTransform(scene_prim)
            if abs(scene_xf.GetDeterminant()) > 1e-18:
                local_matrix = matrix * scene_xf.GetInverse()
    t = local_matrix.ExtractTranslation()
    rot = local_matrix.RemoveScaleShear().ExtractRotation()
    rz, ry, rx = rot.Decompose(Gf.Vec3d(0, 0, 1), Gf.Vec3d(0, 1, 0), Gf.Vec3d(1, 0, 0))
    return {
        'translate': [round(float(t[0]), 4), round(float(t[1]), 4), round(float(t[2]), 4)],
        'rotate': [round(float(rx), 3), round(float(ry), 3), round(float(rz), 3)],
    }


def apply_light_overrides(stage, overrides, spatial_scale=1.0, intensity_scale=1.0):
    import math
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
    if not isinstance(overrides, list):
        return
    try:
        pos_scale = float(spatial_scale)
        if not math.isfinite(pos_scale) or pos_scale <= 0.0:
            pos_scale = 1.0
    except (TypeError, ValueError):
        pos_scale = 1.0
    try:
        int_scale = float(intensity_scale)
        if not math.isfinite(int_scale) or int_scale < 0.0:
            int_scale = 1.0
    except (TypeError, ValueError):
        int_scale = 1.0
    valid_types = {
        'DistantLight', 'RectLight', 'DiskLight', 'SphereLight', 'CylinderLight', 'DomeLight'
    }
    for item in overrides:
        if not isinstance(item, dict):
            continue
        path_str = item.get('lightPath', '').strip()
        if not path_str:
            continue

        mode = item.get('mode')
        prim = stage.GetPrimAtPath(Sdf.Path(path_str))
        if mode != 'create' and (not prim or not prim.IsValid()):
            alt_path = Sdf.Path('/Scene' + ('' if path_str.startswith('/') else '/') + path_str)
            alt_prim = stage.GetPrimAtPath(alt_path)
            if alt_prim and alt_prim.IsValid():
                prim = alt_prim
                path_str = str(prim.GetPath())
            else:
                for p in stage.Traverse(Usd.TraverseInstanceProxies()):
                    p_path = str(p.GetPath())
                    if ('Light' in p.GetTypeName() or (hasattr(UsdLux, 'LightAPI') and p.HasAPI(UsdLux.LightAPI))):
                        if p_path.endswith(path_str) or p.GetName() == path_str.lstrip('/'):
                            prim = p
                            path_str = p_path
                            break

        light_type = item.get('lightType')
        if light_type not in valid_types:
            light_type = None

        if mode == 'create' or not prim or not prim.IsValid():
            target_path = path_str if path_str.startswith('/') else ('/Scene/' + path_str)
            sdf_path = Sdf.Path(target_path)
            # Ensure intermediate parent prims exist as Xforms so created lights are valid in Hydra
            parent_path = sdf_path.GetParentPath()
            ancestors = []
            while parent_path and parent_path != Sdf.Path.absoluteRootPath:
                ancestors.append(parent_path)
                parent_path = parent_path.GetParentPath()
            for anc in reversed(ancestors):
                anc_prim = stage.GetPrimAtPath(anc)
                if not anc_prim or not anc_prim.IsValid():
                    UsdGeom.Xform.Define(stage, anc)
            if not light_type:
                lower = target_path.lower()
                if 'dome' in lower or 'env' in lower or 'ambient' in lower:
                    light_type = 'DomeLight'
                elif 'sphere' in lower or 'point' in lower:
                    light_type = 'SphereLight'
                elif 'rect' in lower or 'area' in lower:
                    light_type = 'RectLight'
                elif 'disk' in lower:
                    light_type = 'DiskLight'
                elif 'cylinder' in lower:
                    light_type = 'CylinderLight'
                else:
                    light_type = 'DistantLight'
            define_cls = getattr(UsdLux, light_type, UsdLux.DistantLight)
            light_schema = define_cls.Define(stage, sdf_path)
            prim = light_schema.GetPrim()
            if hasattr(UsdLux, 'ShadowAPI'):
                shadow_api = UsdLux.ShadowAPI.Apply(prim)
                shadow_api.CreateShadowEnableAttr().Set(True)
            path_str = str(prim.GetPath())

        if prim.IsInstanceProxy():
            curr = prim
            while curr and not curr.IsPseudoRoot():
                if curr.IsInstance():
                    curr.SetInstanceable(False)
                    break
                curr = curr.GetParent()
            prim = stage.GetPrimAtPath(Sdf.Path(path_str))
            if not prim or not prim.IsValid():
                continue

        if hasattr(UsdLux, 'LightAPI') and not prim.HasAPI(UsdLux.LightAPI):
            UsdLux.LightAPI.Apply(prim)

        # Apply transform if specified (positions scale by pos_scale)
        t_val = item.get('translate')
        r_val = item.get('rotate')
        s_val = item.get('scale')
        if t_val is not None or r_val is not None or s_val is not None:
            xformable = UsdGeom.Xformable(prim)
            xformable.ClearXformOpOrder()
            xform_api = UsdGeom.XformCommonAPI(prim)
            if isinstance(t_val, list) and len(t_val) == 3:
                xform_api.SetTranslate(Gf.Vec3d(
                    float(t_val[0]) * pos_scale,
                    float(t_val[1]) * pos_scale,
                    float(t_val[2]) * pos_scale,
                ))
            if isinstance(r_val, list) and len(r_val) == 3:
                xform_api.SetRotate(
                    Gf.Vec3f(float(r_val[0]), float(r_val[1]), float(r_val[2])),
                    UsdGeom.XformCommonAPI.RotationOrderXYZ,
                )
            if isinstance(s_val, list) and len(s_val) == 3:
                xform_api.SetScale(Gf.Vec3f(float(s_val[0]), float(s_val[1]), float(s_val[2])))
        elif abs(pos_scale - 1.0) > 1e-9:
            try:
                local_mat = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
                xform_data = decompose_camera_transform(local_mat)
                tx, ty, tz = xform_data['translate']
                rx, ry, rz = xform_data['rotate']
                if abs(tx) > 1e-9 or abs(ty) > 1e-9 or abs(tz) > 1e-9:
                    xformable = UsdGeom.Xformable(prim)
                    xformable.ClearXformOpOrder()
                    xform_api = UsdGeom.XformCommonAPI(prim)
                    xform_api.SetTranslate(Gf.Vec3d(tx * pos_scale, ty * pos_scale, tz * pos_scale))
                    xform_api.SetRotate(Gf.Vec3f(rx, ry, rz), UsdGeom.XformCommonAPI.RotationOrderXYZ)
            except Exception:
                pass

        enabled = item.get('enabled', True)
        if not enabled:
            if prim.HasAttribute('inputs:intensity'):
                prim.GetAttribute('inputs:intensity').Set(0.0)
            if prim.HasAttribute('intensity'):
                prim.GetAttribute('intensity').Set(0.0)
            if not prim.HasAttribute('inputs:intensity') and not prim.HasAttribute('intensity'):
                prim.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float).Set(0.0)
            continue

        if item.get('intensity') is not None:
            val = float(item['intensity']) * int_scale
            attr = prim.GetAttribute('inputs:intensity') if prim.HasAttribute('inputs:intensity') else prim.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float)
            attr.Set(val)
            if prim.HasAttribute('intensity'):
                prim.GetAttribute('intensity').Set(val)
        elif abs(int_scale - 1.0) > 1e-9:
            base_val = None
            if prim.HasAttribute('inputs:intensity'):
                base_val = prim.GetAttribute('inputs:intensity').Get()
            elif prim.HasAttribute('intensity'):
                base_val = prim.GetAttribute('intensity').Get()
            val = float(base_val if base_val is not None else 1.0) * int_scale
            attr = prim.GetAttribute('inputs:intensity') if prim.HasAttribute('inputs:intensity') else prim.CreateAttribute('inputs:intensity', Sdf.ValueTypeNames.Float)
            attr.Set(val)
            if prim.HasAttribute('intensity'):
                prim.GetAttribute('intensity').Set(val)

        if item.get('exposure') is not None:
            val = float(item['exposure'])
            attr = prim.GetAttribute('inputs:exposure') if prim.HasAttribute('inputs:exposure') else prim.CreateAttribute('inputs:exposure', Sdf.ValueTypeNames.Float)
            attr.Set(val)
            if prim.HasAttribute('exposure'):
                prim.GetAttribute('exposure').Set(val)

        if item.get('color') is not None:
            c = item['color']
            if isinstance(c, list) and len(c) == 3:
                vec = Gf.Vec3f(float(c[0]), float(c[1]), float(c[2]))
                attr = prim.GetAttribute('inputs:color') if prim.HasAttribute('inputs:color') else prim.CreateAttribute('inputs:color', Sdf.ValueTypeNames.Color3f)
                attr.Set(vec)
                if prim.HasAttribute('color'):
                    prim.GetAttribute('color').Set(vec)

        if item.get('enableColorTemperature') is not None:
            b_val = bool(item['enableColorTemperature'])
            attr = prim.GetAttribute('inputs:enableColorTemperature') if prim.HasAttribute('inputs:enableColorTemperature') else prim.CreateAttribute('inputs:enableColorTemperature', Sdf.ValueTypeNames.Bool)
            attr.Set(b_val)
            if prim.HasAttribute('enableColorTemperature'):
                prim.GetAttribute('enableColorTemperature').Set(b_val)

        if item.get('colorTemperature') is not None:
            val = float(item['colorTemperature'])
            attr = prim.GetAttribute('inputs:colorTemperature') if prim.HasAttribute('inputs:colorTemperature') else prim.CreateAttribute('inputs:colorTemperature', Sdf.ValueTypeNames.Float)
            attr.Set(val)
            if prim.HasAttribute('colorTemperature'):
                prim.GetAttribute('colorTemperature').Set(val)

        for field, attr_name, scale_linear in (
            ('width', 'inputs:width', True),
            ('height', 'inputs:height', True),
            ('radius', 'inputs:radius', True),
            ('angle', 'inputs:angle', False),
        ):
            if item.get(field) is not None:
                val = float(item[field]) * (pos_scale if scale_linear else 1.0)
                attr = prim.GetAttribute(attr_name) if prim.HasAttribute(attr_name) else prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Float)
                attr.Set(val)


def inspect_stage_materials(request):
    from pxr import Usd, UsdShade
    graph = request['graph']
    prev_skip = globals().get('_SKIP_SIMULATION', False)
    globals()['_SKIP_SIMULATION'] = True
    try:
        stage, alive, _ = compile_graph(graph, reload=bool(request.get('reload', False)))
    finally:
        globals()['_SKIP_SIMULATION'] = prev_skip
    materials = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdShade.Material):
            materials.append({
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
            })
    return {'materials': materials}


def inspect_stage_lights(request):
    from pxr import Usd, UsdGeom, UsdLux
    graph = request['graph']
    with _skip_non_mesh_simulation(skip_hair=True):
        stage, alive, _ = compile_graph(graph, reload=bool(request.get('reload', False)))
    lights = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        type_name = prim.GetTypeName()
        is_light = 'Light' in type_name or prim.HasAPI(UsdLux.LightAPI) if hasattr(UsdLux, 'LightAPI') else ('Light' in type_name)
        if is_light:
            intensity = 1.0
            if prim.HasAttribute('inputs:intensity'):
                intensity = prim.GetAttribute('inputs:intensity').Get() or 1.0
            elif prim.HasAttribute('intensity'):
                intensity = prim.GetAttribute('intensity').Get() or 1.0

            exposure = 0.0
            if prim.HasAttribute('inputs:exposure'):
                exposure = prim.GetAttribute('inputs:exposure').Get() or 0.0
            elif prim.HasAttribute('exposure'):
                exposure = prim.GetAttribute('exposure').Get() or 0.0

            color = [1.0, 1.0, 1.0]
            if prim.HasAttribute('inputs:color'):
                val = prim.GetAttribute('inputs:color').Get()
                if val:
                    color = [float(val[0]), float(val[1]), float(val[2])]
            elif prim.HasAttribute('color'):
                val = prim.GetAttribute('color').Get()
                if val:
                    color = [float(val[0]), float(val[1]), float(val[2])]

            temp_enabled = False
            if prim.HasAttribute('inputs:enableColorTemperature'):
                temp_enabled = bool(prim.GetAttribute('inputs:enableColorTemperature').Get())
            elif prim.HasAttribute('enableColorTemperature'):
                temp_enabled = bool(prim.GetAttribute('enableColorTemperature').Get())

            temp = 6500.0
            if prim.HasAttribute('inputs:colorTemperature'):
                temp = float(prim.GetAttribute('inputs:colorTemperature').Get() or 6500.0)
            elif prim.HasAttribute('colorTemperature'):
                temp = float(prim.GetAttribute('colorTemperature').Get() or 6500.0)

            xform_data = {'translate': [0.0, 0.0, 0.0], 'rotate': [0.0, 0.0, 0.0]}
            try:
                local_mat = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
                xform_data = decompose_camera_transform(local_mat)
            except Exception:
                pass

            texture_file = None
            texture_format = None
            dome_rotation = None
            if type_name == 'DomeLight':
                tex_attr = prim.GetAttribute('inputs:texture:file') or prim.GetAttribute('texture:file')
                if tex_attr and tex_attr.IsValid():
                    asset_val = tex_attr.Get()
                    if asset_val is not None:
                        texture_file = str(getattr(asset_val, 'resolvedPath', '') or getattr(asset_val, 'path', '') or '')
                fmt_attr = prim.GetAttribute('inputs:texture:format') or prim.GetAttribute('texture:format')
                if fmt_attr and fmt_attr.IsValid():
                    fmt_val = fmt_attr.Get()
                    if fmt_val:
                        texture_format = str(fmt_val)
                try:
                    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                        if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                            val = op.Get()
                            if val is not None:
                                dome_rotation = float(val)
                except Exception:
                    pass
                if dome_rotation is None:
                    dome_rotation = float(xform_data['rotate'][1])

            entry = {
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
                'type': type_name,
                'intensity': float(intensity),
                'exposure': float(exposure),
                'color': color,
                'enableColorTemperature': temp_enabled,
                'colorTemperature': temp,
                'translate': xform_data['translate'],
                'rotate': xform_data['rotate'],
            }
            if type_name == 'DomeLight':
                entry['textureFile'] = texture_file or ''
                entry['textureFormat'] = texture_format or 'latlong'
                entry['rotation'] = dome_rotation if dome_rotation is not None else 0.0
            lights.append(entry)
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or 'Y')
    scene_bounds = None
    try:
        from viewport_bounds import compute_visible_geometry_bounds
        bbox_range = compute_visible_geometry_bounds(stage, Usd.TimeCode.Default())
        if bbox_range and not bbox_range.IsEmpty():
            bmin = bbox_range.GetMin()
            bmax = bbox_range.GetMax()
            size = bmax - bmin
            center = (bmin + bmax) * 0.5
            radius = float(size.GetLength()) * 0.5
            if radius > 1e-6:
                scene_bounds = {
                    'center': [float(center[0]), float(center[1]), float(center[2])],
                    'size': [float(size[0]), float(size[1]), float(size[2])],
                    'radius': radius,
                }
    except Exception:
        pass
    return {
        'lights': lights,
        'metersPerUnit': meters_per_unit,
        'upAxis': up_axis,
        'sceneBounds': scene_bounds,
    }


def reuse_handoff(request):
    import copy
    from pxr import Usd,UsdGeom
    donor=request['donorGraph'];graph=request['graph']
    def semantic(value):
        value=copy.deepcopy(value);target=value['targetNodeId'];value['targetNodeId']='@target'
        for node in value['nodes']:
            if node['id']==target:node['id']='@target'
        for edge in value['edges']:
            if edge['target']==target:edge['target']='@target';edge['id']='@input:'+edge['source']
        value['nodes'].sort(key=lambda n:n['id']);value['edges'].sort(key=lambda e:e['id']);value['dependencies'].sort(key=lambda d:d['id'])
        return graph_digest(value)
    if semantic(graph)!=semantic(donor):raise ValueError('Shared handoff inputs differ; create a separate handoff')
    checked=coordinate_preflight({'graph':donor,'app':request['policy']['profile']['app'],'upAxis':request['conversion']['upAxis'],'metersPerUnit':request['conversion']['metersPerUnit'],'scale':request['conversion']['scale'],'measure':False})
    if checked['draft']['inputRevision']!=request['conversion']['inputRevision'] or graph_digest(donor)!=request['conversion']['graphRevision']:raise ValueError('Original handoff preparation is out of date; create a new handoff')
    layer=Usd.Stage.Open(request['path'])
    if not layer:raise ValueError('Unable to open shared handoff')
    layer.Reload()
    if layer.GetRootLayer().customLayerData.get('orchflowNamespaceVersion')!=2:raise ValueError('Recreate this handoff using the current simplified scene hierarchy before reusing it')
    root=layer.GetDefaultPrim();identity=root.GetAttribute('userProperties:orchflowRoundTripId').Get() if root else None
    if not identity or (request.get('roundTripId') and identity!=request['roundTripId']):raise ValueError('Shared handoff round-trip identity changed')
    if str(UsdGeom.GetStageUpAxis(layer))!=checked['draft']['upAxis'] or UsdGeom.GetStageMetersPerUnit(layer)!=checked['draft']['metersPerUnit']:raise ValueError('Shared handoff metadata differs from preparation')
    edges={e['source']:e['id'] for e in donor['edges'] if e['target']==donor['targetNodeId']}
    for edge in graph['edges']:
        if edge['target']==graph['targetNodeId']:edge['id']=edges[edge['source']]
    checked['draft']['graphRevision']=graph_digest(graph)
    checked['draft']['app']=request['policy']['profile']['app']
    return {'path':request['path'],'layerPaths':request['layerPaths'],'policy':request['policy'],'draft':checked['draft'],'inputEdges':edges,'selection':request.get('selection')}


def _read_radiance_hdr(path):
    import numpy as np

    with open(path, 'rb') as fh:
        data = fh.read()
    # Parse header up to blank line
    pos = 0
    n = len(data)
    while pos < n:
        nl = data.find(b'\n', pos)
        if nl < 0:
            raise ValueError('Invalid HDR header')
        line = data[pos:nl].strip()
        pos = nl + 1
        if not line:
            break
    # Resolution line, e.g. "-Y 1024 +X 2048"
    nl = data.find(b'\n', pos)
    if nl < 0:
        raise ValueError('Missing HDR resolution line')
    res_tokens = data[pos:nl].decode('ascii', errors='replace').strip().split()
    pos = nl + 1
    if len(res_tokens) != 4:
        raise ValueError(f'Unsupported HDR resolution: {res_tokens}')
    h = int(res_tokens[1])
    w = int(res_tokens[3])
    rgbe = np.empty((h, w, 4), dtype=np.uint8)
    raw = memoryview(data)
    for y in range(h):
        if (
            8 <= w <= 0x7FFF
            and pos + 4 <= n
            and raw[pos] == 2
            and raw[pos + 1] == 2
            and ((raw[pos + 2] << 8) | raw[pos + 3]) == w
        ):
            pos += 4
            for ch in range(4):
                x = 0
                while x < w:
                    if pos >= n:
                        raise ValueError('Truncated HDR RLE scanline')
                    code = raw[pos]
                    pos += 1
                    if code == 0:
                        raise ValueError(f'Invalid HDR RLE code: {code}')
                    # 128 is the longest literal packet. Only larger codes repeat a byte.
                    if code > 128:
                        run = code - 128
                        if pos >= n or x + run > w:
                            raise ValueError('Invalid HDR RLE run')
                        val = raw[pos]
                        pos += 1
                        rgbe[y, x : x + run, ch] = val
                        x += run
                    else:
                        run = code
                        if pos + run > n or x + run > w:
                            raise ValueError('Invalid HDR RLE literal run')
                        rgbe[y, x : x + run, ch] = np.frombuffer(
                            raw[pos : pos + run], dtype=np.uint8
                        )
                        pos += run
                        x += run
        else:
            row_bytes = w * 4
            if pos + row_bytes > n:
                raise ValueError('Truncated uncompressed HDR scanline')
            rgbe[y] = np.frombuffer(raw[pos : pos + row_bytes], dtype=np.uint8).reshape(w, 4)
            pos += row_bytes
    if res_tokens[0] == '+Y':
        rgbe = rgbe[::-1]
    if res_tokens[2] == '-X':
        rgbe = rgbe[:, ::-1]
    e = rgbe[..., 3].astype(np.float32)
    mask = e > 0
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    if np.any(mask):
        scale = np.ldexp(np.ones_like(e), (e - 136.0).astype(np.int32))
        rgb[mask] = (rgbe[mask, :3].astype(np.float32) + 0.5) * scale[mask, None]
    return rgb


def _write_radiance_hdr(path, rgb):
    import numpy as np

    h, w = rgb.shape[:2]
    arr = np.maximum(np.asarray(rgb, dtype=np.float32)[..., :3], 0.0)
    v = np.max(arr, axis=-1)
    mask = v >= 1e-32
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    if np.any(mask):
        mant, exp = np.frexp(v[mask])
        scale = (mant * 256.0) / v[mask]
        rgbe[mask, :3] = np.clip(arr[mask] * scale[:, None], 0.0, 255.0).astype(np.uint8)
        rgbe[mask, 3] = np.clip(exp + 128, 1, 255).astype(np.uint8)
    header = f'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n'.encode('ascii')
    tmp_path = f'{path}.{os.getpid()}.tmp'
    with open(tmp_path, 'wb') as fh:
        fh.write(header)
        fh.write(rgbe.tobytes())
    os.replace(tmp_path, path)


def _load_hdri_rgb_float(path):
    import numpy as np

    ext = os.path.splitext(path)[1].lower()
    if ext == '.exr':
        import OpenEXR

        with OpenEXR.File(path) as image:
            channels = image.channels()
            rgb = channels.get('RGB') or channels.get('RGBA')
            if rgb is not None:
                return np.asarray(rgb.pixels[..., :3], dtype=np.float32), True
            if 'Y' in channels:
                luminance = np.asarray(channels['Y'].pixels, dtype=np.float32)
                return np.repeat(luminance[..., None], 3, axis=-1), True
        raise ValueError('EXR environment needs RGB or luminance channels')

    try:
        import OpenImageIO as oiio  # type: ignore

        inp = oiio.ImageInput.open(path)
        if inp is not None:
            try:
                pixels = inp.read_image('float')
            finally:
                inp.close()
            if pixels is not None:
                arr = np.asarray(pixels, dtype=np.float32)
                if arr.ndim == 2:
                    arr = np.repeat(arr[..., None], 3, axis=-1)
                elif arr.shape[-1] >= 3:
                    arr = arr[..., :3]
                return arr, ext in ('.hdr', '.exr')
    except Exception:
        pass

    if ext == '.hdr':
        return _read_radiance_hdr(path), True

    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert('RGB')
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return arr, False


def _gaussian_blur_equirectangular(rgb, blur_amount):
    import math
    import numpy as np

    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        return rgb
    # Cap working resolution to 1024px wide since blurred HDRIs have no fine detail
    target_w = min(w, 1024)
    target_h = max(2, int(round(h * (target_w / float(w)))))
    sigma = (float(blur_amount) ** 1.5) * (target_w * 0.06)
    if sigma < 0.35:
        return rgb

    # Downsample when sigma is large so the 1D kernel stays compact and fast
    work_scale = max(1.0, sigma / 4.0)
    work_w = max(16, int(round(target_w / work_scale)))
    work_h = max(8, int(round(target_h / work_scale)))
    sigma_work = sigma * (work_w / float(target_w))

    def _resize_bilinear(img, out_h, out_w):
        ih, iw = img.shape[:2]
        if ih == out_h and iw == out_w:
            return img
        ys = np.linspace(0.0, ih - 1.0, out_h, dtype=np.float32)
        xs = np.linspace(0.0, iw - 1.0, out_w, dtype=np.float32)
        y0 = np.floor(ys).astype(np.int32)
        x0 = np.floor(xs).astype(np.int32)
        y1 = np.minimum(y0 + 1, ih - 1)
        x1 = np.minimum(x0 + 1, iw - 1)
        wy = (ys - y0)[:, None, None]
        wx = (xs - x0)[None, :, None]
        top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
        bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
        return top * (1.0 - wy) + bot * wy

    work = _resize_bilinear(rgb, work_h, work_w)
    radius = max(1, int(math.ceil(sigma_work * 3.0)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / max(sigma_work, 1e-4)) ** 2)
    kernel /= np.sum(kernel)

    # Horizontal pass with wrap-around for 360-degree seamless equirectangular maps
    pad_x = np.pad(work, ((0, 0), (radius, radius), (0, 0)), mode='wrap')
    out_x = np.zeros_like(work)
    for k_idx, weight in enumerate(kernel):
        out_x += weight * pad_x[:, k_idx : k_idx + work_w, :]

    # Vertical pass with edge clamping at poles
    pad_y = np.pad(out_x, ((radius, radius), (0, 0), (0, 0)), mode='edge')
    out_y = np.zeros_like(work)
    for k_idx, weight in enumerate(kernel):
        out_y += weight * pad_y[k_idx : k_idx + work_h, :, :]

    return _resize_bilinear(out_y, target_h, target_w)


def _blur_hdri_texture(src_path, blur_amount):
    import hashlib
    import os
    import sys
    import tempfile

    blur = max(0.0, min(1.0, float(blur_amount or 0.0)))
    if blur <= 1e-4 or not src_path or not os.path.isfile(src_path):
        return src_path
    try:
        abs_path = os.path.abspath(src_path)
        st = os.stat(abs_path)
        key = hashlib.sha256(
            f'v2|{os.path.normcase(abs_path)}|{st.st_mtime_ns}|{st.st_size}|{blur:.3f}'.encode('utf-8')
        ).hexdigest()[:20]
        cache_dir = os.path.join(tempfile.gettempdir(), 'sublayer_hdri_blur_cache')
        os.makedirs(cache_dir, exist_ok=True)
        ext = os.path.splitext(abs_path)[1].lower()
        cand_exts = (ext,) if ext in ('.hdr', '.exr') else ('.png',)
        for cand_ext in cand_exts:
            cand_path = os.path.join(cache_dir, f'hdri_{key}{cand_ext}')
            if os.path.isfile(cand_path):
                _touch_cache_file(cand_path)
                return cand_path
        rgb, is_hdr = _load_hdri_rgb_float(abs_path)
        blurred = _gaussian_blur_equirectangular(rgb, blur)
        out_ext = ext if is_hdr else '.png'
        out_path = os.path.join(cache_dir, f'hdri_{key}{out_ext}')
        if out_ext == '.exr':
            import numpy as np
            import OpenEXR

            tmp_path = f'{out_path}.{os.getpid()}.tmp.exr'
            with OpenEXR.File({}, {'RGB': np.ascontiguousarray(blurred, dtype=np.float32)}) as image:
                image.write(tmp_path)
            os.replace(tmp_path, out_path)
        elif is_hdr:
            _write_radiance_hdr(out_path, blurred)
        else:
            import numpy as np
            from PIL import Image

            u8 = np.clip(np.round(blurred * 255.0), 0, 255).astype(np.uint8)
            tmp_path = f'{out_path}.{os.getpid()}.tmp.png'
            Image.fromarray(u8, mode='RGB').save(tmp_path)
            os.replace(tmp_path, out_path)
        hdri_files = [
            os.path.join(cache_dir, name)
            for name in os.listdir(cache_dir)
            if name.startswith('hdri_') and '.tmp' not in name
        ]
        if len(hdri_files) > 24:
            hdri_files.sort(key=lambda p: os.path.getmtime(p))
            for old_file in hdri_files[:-24]:
                try:
                    os.remove(old_file)
                except OSError:
                    pass
        return out_path
    except Exception as err:
        sys.stderr.write(f'HDRI blur fallback to original texture ({src_path}): {err}\n')
        return src_path


def _apply_single_hdri_dome(stage, prim_path_str, params, files, create=True):
    from pxr import Gf, Sdf, UsdGeom, UsdLux
    if not prim_path_str or not prim_path_str.startswith('/'):
        return None
    sdf_path = Sdf.Path(prim_path_str)

    def _unwrap_proxy(p):
        if p and p.IsValid() and p.IsInstanceProxy():
            curr = p
            while curr and not curr.IsPseudoRoot():
                if curr.IsInstance():
                    curr.SetInstanceable(False)
                    break
                curr = curr.GetParent()
            return stage.GetPrimAtPath(sdf_path)
        return p

    enabled = bool(params.get('enabled', True))
    if not enabled:
        existing = _unwrap_proxy(stage.GetPrimAtPath(sdf_path))
        if existing and existing.IsValid():
            over = stage.OverridePrim(sdf_path)
            over.SetActive(False)
        return None
    if create:
        parent_path = sdf_path.GetParentPath()
        ancestors = []
        while parent_path and parent_path != Sdf.Path.absoluteRootPath:
            ancestors.append(parent_path)
            parent_path = parent_path.GetParentPath()
        for anc in reversed(ancestors):
            anc_prim = stage.GetPrimAtPath(anc)
            if not anc_prim or not anc_prim.IsValid():
                UsdGeom.Xform.Define(stage, anc)
        dome = UsdLux.DomeLight.Define(stage, sdf_path)
        prim = dome.GetPrim()
        prim.SetActive(True)
        if hasattr(UsdLux, 'ShadowAPI'):
            UsdLux.ShadowAPI.Apply(prim).CreateShadowEnableAttr().Set(True)
    else:
        prim = _unwrap_proxy(stage.GetPrimAtPath(sdf_path))
        if not prim or not prim.IsValid():
            return None
        prim.SetActive(True)
        dome = UsdLux.DomeLight(prim)

    if create or params.get('intensity') is not None:
        dome.CreateIntensityAttr().Set(float(params.get('intensity', 1.0)))
    if create or params.get('exposure') is not None:
        dome.CreateExposureAttr().Set(float(params.get('exposure', 0.0)))
    if create or params.get('color') is not None:
        col = params.get('color') or [1.0, 1.0, 1.0]
        if isinstance(col, list) and len(col) >= 3:
            dome.CreateColorAttr().Set(Gf.Vec3f(float(col[0]), float(col[1]), float(col[2])))
    if create or params.get('textureFormat') is not None:
        fmt = str(params.get('textureFormat') or 'latlong')
        if fmt not in ('latlong', 'automatic', 'angular', 'mirroredBall'):
            fmt = 'latlong'
        dome.CreateTextureFormatAttr().Set(fmt)

    dep_id = params.get('textureDependencyId')
    blur_val = params.get('blur')
    if dep_id and dep_id in files:
        tex_path = _blur_hdri_texture(files[dep_id], float(blur_val or 0.0))
        dome.CreateTextureFileAttr().Set(Sdf.AssetPath(tex_path))
    elif not create and blur_val is not None and float(blur_val) > 0.0:
        tex_attr = prim.GetAttribute('inputs:texture:file') or prim.GetAttribute('texture:file')
        if tex_attr and tex_attr.IsValid():
            asset_val = tex_attr.Get()
            existing_tex = str(getattr(asset_val, 'resolvedPath', '') or getattr(asset_val, 'path', '') or '') if asset_val else ''
            if existing_tex and os.path.isfile(existing_tex):
                tex_path = _blur_hdri_texture(existing_tex, float(blur_val))
                dome.CreateTextureFileAttr().Set(Sdf.AssetPath(tex_path))

    if create or params.get('rotation') is not None:
        dome.ClearXformOpOrder()
        dome.OrientToStageUpAxis()
        rot = float(params.get('rotation', 0.0))
        if abs(rot) > 1e-6:
            dome.AddRotateYOp().Set(rot)
    return str(sdf_path)


def apply_hdri(stage, hdri_cfg, files):
    cfg = hdri_cfg if isinstance(hdri_cfg, dict) else {}
    touched = []
    primary_path = '/Scene/OrchFlowHDRI'
    primary_enabled = bool(cfg.get('enabled', True))
    primary = _apply_single_hdri_dome(stage, primary_path, cfg, files, create=True)
    if primary:
        touched.append(primary)
    for item in (cfg.get('domes') or []):
        if not isinstance(item, dict):
            continue
        prim_path = str(item.get('primPath') or '').strip()
        if not prim_path:
            continue
        mode = str(item.get('mode') or 'override')
        # An upstream HDRI node can have the same canonical dome path. When
        # the local primary is soloed, its settings own that path; the upstream
        # OFF override must not deactivate the replacement dome.
        if primary_enabled and mode == 'override' and prim_path == primary_path:
            continue
        p = _apply_single_hdri_dome(stage, prim_path, item, files, create=(mode == 'create'))
        if p:
            touched.append(p)
    return touched


def resolve_hair_lock_query(stage, raw_query):
    """Resolve a saved generated curve leaf to the current curve in its stable groom scope."""
    import re
    from pxr import UsdGeom

    terms = []
    for term in str(raw_query or '').split(','):
        term = term.strip()
        exclusion = term.startswith('!')
        path = term[1:].strip() if exclusion else term
        if re.fullmatch(r'/(?:[A-Za-z0-9_]+/)*HairLocks_Groom(?:_[A-Za-z0-9_]+)?/Curves_[0-9a-fA-F]{8}', path):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive():
                scope = stage.GetPrimAtPath(path.rsplit('/', 1)[0])
                if scope:
                    curves = [
                        child for child in scope.GetChildren()
                        if child.IsActive() and child.IsA(UsdGeom.BasisCurves)
                        and child.HasAttribute('sublayer:hairLockIds')
                    ]
                    if len(curves) == 1:
                        path = str(curves[0].GetPath())
        terms.append(('!' if exclusion else '') + path)
    return ', '.join(terms)


def _hair_query_matches(raw_query, prim_path_str, *, include_facial_on_wildcard=False):
    import fnmatch

    terms = [t.strip().lower() for t in str(raw_query or '').split(',') if t.strip()]
    includes = [t for t in terms if not t.startswith('!')]
    excludes = [t[1:].strip() for t in terms if t.startswith('!') and t[1:].strip()]

    from hair_post_effect import is_generated_path
    if is_generated_path(prim_path_str):
        return False
    low = prim_path_str.lower()
    name_low = prim_path_str.rsplit('/', 1)[-1].lower()

    def _hit(term):
        if term == '*':
            return True
        if any(ch in term for ch in ('*', '?', '[')):
            return fnmatch.fnmatchcase(low, term) or fnmatch.fnmatchcase(name_low, term)
        if term.startswith('/'):
            return low == term or low.startswith(term.rstrip('/') + '/')
        return term in low

    if excludes and any(_hit(t) for t in excludes):
        return False
    if not includes or '*' in includes:
        if not include_facial_on_wildcard and any(tag in low for tag in ('/eyebrow_groom', '/eyelash_groom', '/hairlocks_groom')):
            return False
        return True
    return any(_hit(t) for t in includes)


_SKELETON_INSPECT_CACHE = None


def pose_only_node(prev_graph, next_graph, live_poses):
    if not isinstance(prev_graph, dict) or not isinstance(next_graph, dict) or not live_poses:
        return None
    target_id = next_graph.get('targetNodeId')
    if not target_id or prev_graph.get('targetNodeId') != target_id:
        return None
    if any(
        prev_graph.get(k) != next_graph.get(k)
        for k in set(prev_graph.keys()) | set(next_graph.keys())
        if k != 'nodes'
    ):
        return None
    prev_nodes = prev_graph.get('nodes')
    next_nodes = next_graph.get('nodes')
    if not isinstance(prev_nodes, list) or not isinstance(next_nodes, list) or len(prev_nodes) != len(next_nodes):
        return None
    changed_node = None
    for pn, nn in zip(prev_nodes, next_nodes):
        if pn == nn:
            continue
        if (
            not isinstance(pn, dict)
            or not isinstance(nn, dict)
            or pn.get('id') != nn.get('id')
            or nn.get('id') not in live_poses
            or nn.get('operation') != 'pose'
        ):
            return None
        if {k: v for k, v in pn.items() if k != 'pose'} != {k: v for k, v in nn.items() if k != 'pose'}:
            return None
        if changed_node is not None:
            return None
        changed_node = nn
    return changed_node


def inspect_stage_skeletons(request):
    global _SKELETON_INSPECT_CACHE
    from pxr import Gf, Usd, UsdGeom, UsdSkel

    if request.get('path'):
        stage = _open_source_stage(request['path'], reload=bool(request.get('reload', False)))
        alive = [stage]
    else:
        import copy
        graph = request['graph']
        reload_flag = bool(request.get('reload', False))
        stage = None
        has_bvh = any(entry.get('bvh') is not None for node in graph['nodes']
                      for entry in (node.get('pose') or {}).get('entries', [])) or any(
            str(dependency.get('path', '')).lower().endswith('.bvh') for dependency in graph['dependencies']
        )
        if not reload_flag and not has_bvh and _SKELETON_INSPECT_CACHE is not None:
            c_graph, c_stage, c_alive, c_poses = _SKELETON_INSPECT_CACHE
            if graph == c_graph:
                stage, alive = c_stage, c_alive
            else:
                changed = pose_only_node(c_graph, graph, c_poses)
                if changed is not None:
                    from pose_node import update_live_pose
                    if update_live_pose(changed, c_poses[changed['id']]):
                        update_rigid_character_attachments(c_stage)
                        _SKELETON_INSPECT_CACHE = (graph, c_stage, c_alive, c_poses)
                        stage, alive = c_stage, c_alive
        if stage is None:
            live_poses = {}
            inspect_graph = dict(graph)
            target_id = inspect_graph.get('targetNodeId')
            if target_id and inspect_graph.get('_includeAllCharacterInputs', True) and isinstance(inspect_graph.get('nodes'), list):
                inspect_graph['nodes'] = [
                    {**n, '_includeAllCharacterInputs': True}
                    if n.get('id') == target_id and n.get('operation') == 'character'
                    else n
                    for n in inspect_graph['nodes']
                ]
            with _skip_non_mesh_simulation(skip_hair=True):
                stage, alive, _ = compile_graph(inspect_graph, reload_flag, live_poses=live_poses)
            _SKELETON_INSPECT_CACHE = (graph, stage, alive, live_poses)
    cache = UsdSkel.Cache()
    for p in stage.Traverse():
        if p.IsA(UsdSkel.Root):
            cache.Populate(UsdSkel.Root(p), Usd.PrimDefaultPredicate)
    sample_time = float(request.get('frame', stage.GetStartTimeCode()))
    xforms = UsdGeom.XformCache(sample_time)
    skeletons = []
    animations = []
    prims = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdSkel.Skeleton):
            skel = UsdSkel.Skeleton(prim)
            joints = skel.GetJointsAttr().Get()
            query = cache.GetSkelQuery(skel)
            anim_query = query.GetAnimQuery() if query else None
            blend_shapes = list(anim_query.GetBlendShapeOrder()) if anim_query else []
            blend_weights = list(anim_query.ComputeBlendShapeWeights(sample_time) or []) if anim_query else []
            local = query.ComputeJointLocalTransforms(sample_time) if query else skel.GetRestTransformsAttr().Get()
            rest_local = skel.GetRestTransformsAttr().Get() or local
            joint_data = []
            rest_joint_data = []
            world_points = []
            world_axes = []
            if local:
                translations, rotations, scales = UsdSkel.DecomposeTransforms(local)
                joint_data = [{'name':str(name), 'translation':list(t), 'rotation':[q.GetReal(), *q.GetImaginary()], 'scale':list(scale), 'rotationOffset':[0,0,0], 'translationOffset':[0,0,0]} for name,t,q,scale in zip(joints, translations, rotations, scales)]
                if rest_local and len(rest_local) == len(joints):
                    r_t, r_q, r_s = UsdSkel.DecomposeTransforms(rest_local)
                    rest_joint_data = [{'translation':list(t), 'rotation':[q.GetReal(), *q.GetImaginary()], 'scale':list(scale)} for t,q,scale in zip(r_t, r_q, r_s)]
                world = xforms.GetLocalToWorldTransform(prim)
                skel_transforms = query.ComputeJointSkelTransforms(sample_time) if query else []
                world_mats = [m * world for m in skel_transforms]
                world_points = [list(wm.ExtractTranslation()) for wm in world_mats]
                world_axes = [
                    [
                        list(wm.TransformDir(Gf.Vec3d(1, 0, 0)).GetNormalized()),
                        list(wm.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()),
                        list(wm.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()),
                    ]
                    for wm in world_mats
                ]
            facial_controls = []
            try:
                from pose_node import _find_head_dna_source
                head_dna = _find_head_dna_source(prim)
                if head_dna:
                    from metahuman_riglogic import get_facial_riglogic_solver
                    f_solver = get_facial_riglogic_solver(head_dna)
                    if f_solver is not None:
                        facial_controls = list(f_solver.raw_control_names)
            except Exception:
                facial_controls = []
            skeletons.append({
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
                'joints': [str(j) for j in joints] if joints else [],
                'blendShapes':blend_shapes, 'blendShapeWeights':blend_weights,
                'poseJoints': joint_data, 'restJoints': rest_joint_data, 'worldPoints':world_points, 'worldAxes': world_axes, 'parents':list(UsdSkel.Topology(joints).GetParentIndices()),
                'skelToWorld': [[float(world[r][c]) for c in range(4)] for r in range(4)] if local else None,
                'instanceProxy': bool(prim.IsInstanceProxy()),
                'bvhSource': bool(prim.GetCustomDataByKey('sublayer:bvhSourceSkeleton')),
                'hasFacialRig': bool(facial_controls),
                'facialControls': facial_controls,
            })
        elif prim.IsA(UsdSkel.Animation):
            anim = UsdSkel.Animation(prim)
            joints = anim.GetJointsAttr().Get()
            samples = set()
            for attr in (anim.GetTranslationsAttr(), anim.GetRotationsAttr(), anim.GetScalesAttr()):
                if attr:
                    samples.update(attr.GetTimeSamples())
            sorted_samples = sorted(samples)
            from bvh_pose import describe_bvh_animation
            bvh = describe_bvh_animation(anim)
            animations.append({
                'path': str(prim.GetPath()),
                'name': prim.GetDisplayName() or prim.GetName(),
                'jointCount': int(len(joints)) if joints else 0,
                'startTime': float(sorted_samples[0]) if sorted_samples else float(stage.GetStartTimeCode()),
                'endTime': float(sorted_samples[-1]) if sorted_samples else float(stage.GetEndTimeCode()),
                'timeSampleCount': len(sorted_samples),
                'instanceProxy': bool(prim.IsInstanceProxy()),
                **({'bvh': {**bvh, 'frameCount': len(sorted_samples),
                            'frameTime': (sorted_samples[1] - sorted_samples[0]) / stage.GetTimeCodesPerSecond()
                            if len(sorted_samples) > 1 else None}} if bvh else {}),
            })
        elif prim.IsA(UsdGeom.Xformable) and str(prim.GetPath()) != '/Scene':
            prims.append({
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
                'typeName': prim.GetTypeName(),
                'isMesh': bool(prim.IsA(UsdGeom.Mesh)),
                'isCurves': bool(prim.IsA(UsdGeom.BasisCurves)),
            })
    return {'skeletons': skeletons, 'animations': animations, 'prims': prims}


def _build_offset_matrix(translation, rotation_deg, scale, pivot=None):
    from pxr import Gf

    tx, ty, tz = [float(v) for v in (translation or [0.0, 0.0, 0.0])]
    rx, ry, rz = [float(v) for v in (rotation_deg or [0.0, 0.0, 0.0])]
    sx, sy, sz = [float(v) for v in (scale or [1.0, 1.0, 1.0])]
    mat = Gf.Matrix4d(1.0)
    mat.SetScale(Gf.Vec3d(sx, sy, sz))
    rot = (
        Gf.Rotation(Gf.Vec3d(1, 0, 0), rx)
        * Gf.Rotation(Gf.Vec3d(0, 1, 0), ry)
        * Gf.Rotation(Gf.Vec3d(0, 0, 1), rz)
    )
    rot_mat = Gf.Matrix4d(1.0)
    rot_mat.SetRotate(rot)
    mat = mat * rot_mat
    if pivot is not None:
        px, py, pz = [float(v) for v in pivot]
        if abs(px) > 1e-12 or abs(py) > 1e-12 or abs(pz) > 1e-12:
            p = Gf.Vec3d(px, py, pz)
            mat.SetTranslateOnly(Gf.Vec3d(tx, ty, tz) + p - mat.TransformDir(p))
            return mat
    mat.SetTranslateOnly(Gf.Vec3d(tx, ty, tz))
    return mat


def _joint_attachment_offset(rule):
    from pxr import Gf

    axes = {
        'X': Gf.Vec3d(1, 0, 0), '-X': Gf.Vec3d(-1, 0, 0),
        'Y': Gf.Vec3d(0, 1, 0), '-Y': Gf.Vec3d(0, -1, 0),
        'Z': Gf.Vec3d(0, 0, 1), '-Z': Gf.Vec3d(0, 0, -1),
    }
    forward = axes.get(rule.get('forwardAxis') or 'Z')
    up = axes.get(rule.get('upAxis') or 'Y')
    if forward is None or up is None or Gf.Dot(forward, up) != 0:
        raise ValueError('Joint attachment Forward and Up must be perpendicular signed axes')
    right = Gf.Cross(up, forward)
    alignment = Gf.Matrix4d(
        right[0], up[0], forward[0], 0,
        right[1], up[1], forward[1], 0,
        right[2], up[2], forward[2], 0,
        0, 0, 0, 1,
    )
    return alignment * _build_offset_matrix(
        rule.get('offsetTranslation'), rule.get('offsetRotation'),
        rule.get('offsetScale'), rule.get('offsetPivot'),
    )


def _character_query_matches(raw_query, prim_path_str):
    if _hair_query_matches(raw_query, prim_path_str):
        return True
    # Also match paths copied from a single-input Source/Hair node (/Scene/...)
    # against multi-input Character branch paths (/Scene/Branch_<hash>/...).
    parts = prim_path_str.split('/')
    if len(parts) >= 4 and parts[1] == 'Scene' and parts[2].startswith('Branch_'):
        unbranched = '/Scene/' + '/'.join(parts[3:])
        return _hair_query_matches(raw_query, unbranched)
    return False


def _prune_unreferenced_character_branches(stage, retained_branches, referenced_prims):
    from pxr import Usd, UsdShade

    root = stage.GetPrimAtPath('/Scene')
    if not root or not root.IsValid():
        return

    ref_by_branch = {}
    for rp in referenced_prims:
        if not rp or not rp.IsValid():
            continue
        parts = str(rp.GetPath()).split('/')
        if len(parts) >= 3 and parts[1] == 'Scene' and parts[2].startswith('Branch_'):
            bpath = f'/Scene/{parts[2]}'
            ref_by_branch.setdefault(bpath, []).append(rp)

    branch_paths = [
        str(child.GetPath())
        for child in root.GetChildren()
        if child.GetName().startswith('Branch_')
    ]

    for branch_path in branch_paths:
        if branch_path in retained_branches:
            continue
        branch_prim = stage.GetPrimAtPath(branch_path)
        if not branch_prim or not branch_prim.IsValid():
            continue

        matched_prims = ref_by_branch.get(branch_path)
        if not matched_prims:
            # No active rule references anything in this non-base branch:
            # disable pass-through by deactivating the branch.
            branch_prim.SetActive(False)
            continue

        keep_paths = {branch_path}
        for mp in matched_prims:
            if not mp.IsValid():
                continue
            cur = mp
            while cur and cur.IsValid() and str(cur.GetPath()) != '/':
                keep_paths.add(str(cur.GetPath()))
                if str(cur.GetPath()) == branch_path:
                    break
                cur = cur.GetParent()
            for desc in Usd.PrimRange(mp):
                keep_paths.add(str(desc.GetPath()))

        # Preserve material definitions & their ancestor scopes so bindings remain valid
        for sub in Usd.PrimRange(branch_prim):
            if sub.IsA(UsdShade.Material):
                cur = sub
                while cur and cur.IsValid() and str(cur.GetPath()) != '/':
                    keep_paths.add(str(cur.GetPath()))
                    if str(cur.GetPath()) == branch_path:
                        break
                    cur = cur.GetParent()
                for desc in Usd.PrimRange(sub):
                    keep_paths.add(str(desc.GetPath()))

        to_deactivate = [
            str(sub.GetPath())
            for sub in Usd.PrimRange(branch_prim)
            if str(sub.GetPath()) not in keep_paths
        ]
        to_deactivate.sort()
        deactivated_prefixes = []
        for path_str in to_deactivate:
            if any(path_str == pref or path_str.startswith(pref + '/') for pref in deactivated_prefixes):
                continue
            prim = stage.GetPrimAtPath(path_str)
            if prim and prim.IsValid() and prim.IsActive():
                prim.SetActive(False)
                deactivated_prefixes.append(path_str)


def _filter_outermost_prims(prims):
    paths = sorted((str(p.GetPath()), p) for p in prims)
    outermost = []
    accepted_prefixes = []
    for path_str, prim in paths:
        if any(path_str == pref or path_str.startswith(pref + '/') for pref in accepted_prefixes):
            continue
        outermost.append(prim)
        accepted_prefixes.append(path_str)
    return outermost


def _find_joint_index(joint_order, wanted_name):
    wanted = str(wanted_name or '').strip()
    if not wanted:
        return None
    for idx, j in enumerate(joint_order):
        if str(j) == wanted:
            return idx
    wanted_low = wanted.lower()
    wanted_leaf = wanted_low.rsplit('/', 1)[-1].split(':')[-1]
    for idx, j in enumerate(joint_order):
        j_low = str(j).lower()
        j_leaf = j_low.rsplit('/', 1)[-1].split(':')[-1]
        if j_low == wanted_low or j_leaf == wanted_leaf:
            return idx
    return None


def _find_opposite_joint_index(joint_order, joint_index):
    import re

    name = str(joint_order[joint_index])
    pairs = {'left': 'right', 'right': 'left', 'l': 'r', 'r': 'l'}
    tokens = re.compile(
        r'(?i:(?<![a-z0-9])(?:left|right|l|r)(?![a-z0-9]))'
        r'|(?<![A-Za-z0-9])(?:Left|Right|left|right|L|R|l|r)(?=[A-Z])'
        r'|(?<=[a-z0-9])(?:Left|Right|L|R)(?=$|[/.:_])'
    )

    def swap(match):
        side = match.group()
        opposite = pairs[side.lower()]
        return opposite.upper() if side.isupper() else opposite.capitalize() if side.istitle() else opposite

    mirrored = tokens.sub(swap, name)
    if mirrored == name:
        return None
    exact = [idx for idx, joint in enumerate(joint_order)
             if idx != joint_index and str(joint).casefold() == mirrored.casefold()]
    if exact:
        return exact[0] if len(exact) == 1 else None
    leaf = mirrored.rsplit('/', 1)[-1].rsplit(':', 1)[-1]
    if leaf == name.rsplit('/', 1)[-1].rsplit(':', 1)[-1]:
        return None
    matches = [idx for idx, joint in enumerate(joint_order)
               if str(joint).rsplit('/', 1)[-1].rsplit(':', 1)[-1].casefold() == leaf.casefold()]
    return matches[0] if len(matches) == 1 else None


def _mirrored_joint_basis(skel_query, source_index, target_index):
    from pxr import Gf

    rest = skel_query.ComputeJointSkelTransforms(atRest=True)
    if not rest or max(source_index, target_index) >= len(rest):
        raise ValueError('Joint attachment mirroring requires skeleton rest transforms')
    source, target = Gf.Matrix4d(rest[source_index]), Gf.Matrix4d(rest[target_index])
    source.SetTranslateOnly(Gf.Vec3d(0))
    target.SetTranslateOnly(Gf.Vec3d(0))
    if not source.GetDeterminant() or not target.GetDeterminant():
        raise ValueError('Joint attachment mirroring requires invertible rest transforms')
    # Reflect across skeleton-local X; translate from the opposite joint's
    # origin even when the two joints' rest positions are asymmetric.
    return source * Gf.Matrix4d(1).SetScale(Gf.Vec3d(-1, 1, 1)) * target.GetInverse()


def _find_head_joint_index(joint_order, wanted_name):
    if str(wanted_name or '').strip():
        return _find_joint_index(joint_order, wanted_name)
    preferred = (
        'head',
        'head_01',
        'head_m',
        'bip01_head',
        'def-head',
        'facial_c_facialroot',
        'j_bip_c_head',
        'neck_02',
    )
    leaves = []
    for idx, j in enumerate(joint_order):
        leaf = str(j).lower().rsplit('/', 1)[-1].split(':')[-1]
        leaves.append((idx, leaf))
    for target in preferred:
        for idx, leaf in leaves:
            if leaf == target:
                return idx
    for idx, leaf in leaves:
        if 'head' in leaf and not any(skip in leaf for skip in ('headend', 'head_end', 'headtop', 'head_top')):
            return idx
    for idx, leaf in leaves:
        if 'head' in leaf:
            return idx
    return None


def _find_head_mesh_prim(stage, wanted_path, skel_cache=None, wanted_skeleton=None):
    from pxr import UsdGeom, UsdSkel

    cand = str(wanted_path or '').strip()
    if cand:
        p = stage.GetPrimAtPath(cand)
        if p and p.IsValid() and p.IsActive() and p.IsA(UsdGeom.Mesh):
            return p
        for prim in stage.Traverse():
            if prim.IsActive() and prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()).endswith(cand):
                return prim
        return None

    meshes = [p for p in stage.Traverse() if p.IsActive() and p.IsA(UsdGeom.Mesh)]
    if not meshes:
        return None
    best = None
    best_rank = None
    for m in meshes:
        name_low = m.GetName().lower()
        path_low = str(m.GetPath()).lower()
        score = 0
        if any(k in name_low for k in ('head', 'scalp', 'face')):
            score += 10
        elif any(k in path_low for k in ('head', 'scalp', 'face')):
            score += 5
        if 'lod0' in name_low or 'head_lod0' in name_low:
            score += 3
        if any(k in name_low for k in ('eye', 'lash', 'teeth', 'tooth', 'saliva', 'cartilage', 'cornea', 'brow', 'beard')):
            score -= 6
        skeleton = UsdSkel.BindingAPI(m).GetInheritedSkeleton() if score >= 5 else None
        is_skinned = bool(skeleton and skel_cache and skel_cache.GetSkinningQuery(m))
        matches_rig = bool(is_skinned and wanted_skeleton and skeleton.GetPath() == wanted_skeleton.GetPath())
        rank = (matches_rig, score, is_skinned)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = m
    return best or meshes[0]


def _triangulate_mesh_indices(mesh_prim):
    import numpy as np
    from pxr import Usd, UsdGeom

    mesh = UsdGeom.Mesh(mesh_prim)
    fvc_attr = mesh.GetFaceVertexCountsAttr()
    fvi_attr = mesh.GetFaceVertexIndicesAttr()
    counts = fvc_attr.Get() if fvc_attr else None
    if not counts and fvc_attr:
        ts = fvc_attr.GetTimeSamples()
        if ts:
            counts = fvc_attr.Get(Usd.TimeCode(ts[0]))
    indices = fvi_attr.Get() if fvi_attr else None
    if not indices and fvi_attr:
        ts = fvi_attr.GetTimeSamples()
        if ts:
            indices = fvi_attr.Get(Usd.TimeCode(ts[0]))
    if not counts or not indices:
        return np.zeros((0, 3), dtype=np.int32)
    counts_np = np.asarray(counts, dtype=np.int32)
    indices_np = np.asarray(indices, dtype=np.int32)
    tris = []
    offset = 0
    for c in counts_np:
        c = int(c)
        if c >= 3 and offset + c <= len(indices_np):
            v0 = indices_np[offset]
            for k in range(1, c - 1):
                tris.append((v0, indices_np[offset + k], indices_np[offset + k + 1]))
        offset += c
    if not tris:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(tris, dtype=np.int32)


def _evaluate_mesh_world_points(prim, tc, xform_cache, skin_entry, rest_only=False):
    import numpy as np
    from pxr import Usd, UsdGeom, Vt

    src_mesh = UsdGeom.Mesh(prim)
    query_tc = Usd.TimeCode.Default() if rest_only else tc
    pts = src_mesh.GetPointsAttr().Get(query_tc)
    if not pts:
        pts = src_mesh.GetPointsAttr().Get()
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)

    xform_cache.SetTime(query_tc)
    if not rest_only and skin_entry is not None:
        sq_skin, sq, bs_query = skin_entry
        pts = Vt.Vec3fArray(pts)
        if bs_query is not None:
            try:
                anim_q = sq.GetAnimQuery()
                weights = anim_q.ComputeBlendShapeWeights(tc) if anim_q else None
                if weights:
                    bs_mapper = sq_skin.GetBlendShapeMapper()
                    if bs_mapper:
                        weights = bs_mapper.Remap(weights)
                    if weights:
                        sub_weights = bs_query.ComputeSubShapeWeights(weights)
                        if sub_weights:
                            bs_query.ComputeDeformedPoints(
                                sub_weights[0],
                                sub_weights[1],
                                sub_weights[2],
                                bs_query.ComputeBlendShapePointIndices(),
                                bs_query.ComputeSubShapePointOffsets(),
                                pts,
                            )
            except Exception:
                pass
        xforms = sq.ComputeSkinningTransforms(tc)
        if xforms:
            mapper = sq_skin.GetJointMapper()
            if mapper:
                xforms = mapper.RemapTransforms(xforms)
            sq_skin.ComputeSkinnedPoints(xforms, pts, tc)
            world_mat = xform_cache.GetLocalToWorldTransform(sq.GetPrim())
        else:
            world_mat = xform_cache.GetLocalToWorldTransform(prim)
    else:
        world_mat = xform_cache.GetLocalToWorldTransform(prim)

    pts_np = np.asarray(pts, dtype=np.float64)
    mat_np = np.asarray(world_mat, dtype=np.float64)
    return pts_np @ mat_np[:3, :3] + mat_np[3, :3]


def _closest_point_on_triangles_batch(points, v0, v1, v2):
    """Vectorized closest-point-on-triangle for points (S,1,3) against candidate tris (S,K,3)."""
    import numpy as np

    ab = v1 - v0
    ac = v2 - v0
    ap = points - v0

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)
    bp = points - v1
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)
    cp = points - v2
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default to interior region
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    w1 = vb / safe_denom
    w2 = vc / safe_denom
    w0 = 1.0 - w1 - w2

    # Region A (vertex 0)
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    w0 = np.where(m_a, 1.0, w0)
    w1 = np.where(m_a, 0.0, w1)
    w2 = np.where(m_a, 0.0, w2)

    # Region B (vertex 1)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    w0 = np.where(m_b, 0.0, w0)
    w1 = np.where(m_b, 1.0, w1)
    w2 = np.where(m_b, 0.0, w2)

    # Region C (vertex 2)
    m_c = (d6 >= 0.0) & (d5 <= d6)
    w0 = np.where(m_c, 0.0, w0)
    w1 = np.where(m_c, 0.0, w1)
    w2 = np.where(m_c, 1.0, w2)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~m_a) & (~m_b)
    v_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1.0), 0.0, 1.0)
    w0 = np.where(m_ab, 1.0 - v_ab, w0)
    w1 = np.where(m_ab, v_ab, w1)
    w2 = np.where(m_ab, 0.0, w2)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~m_a) & (~m_c)
    v_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1.0), 0.0, 1.0)
    w0 = np.where(m_ac, 1.0 - v_ac, w0)
    w1 = np.where(m_ac, 0.0, w1)
    w2 = np.where(m_ac, v_ac, w2)

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~m_b) & (~m_c)
    num_bc = d4 - d3
    den_bc = (d4 - d3) + (d5 - d6)
    v_bc = np.clip(num_bc / np.where(np.abs(den_bc) > 1e-12, den_bc, 1.0), 0.0, 1.0)
    w0 = np.where(m_bc, 0.0, w0)
    w1 = np.where(m_bc, 1.0 - v_bc, w1)
    w2 = np.where(m_bc, v_bc, w2)

    closest = w0[..., None] * v0 + w1[..., None] * v1 + w2[..., None] * v2
    diff = points - closest
    dist2 = np.sum(diff * diff, axis=-1)
    return dist2, w0, w1, w2


def _get_spatial_grid_cls():
    try:
        from spatial_grid import SpatialPointGrid
        return SpatialPointGrid
    except ImportError:
        try:
            from .spatial_grid import SpatialPointGrid
            return SpatialPointGrid
        except ImportError:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            from spatial_grid import SpatialPointGrid
            return SpatialPointGrid


def _bind_roots_to_triangles(roots_np, verts_rest, tris, spatial_grid=None):
    import numpy as np

    num_strands = roots_np.shape[0]
    num_tris = tris.shape[0]
    if num_strands == 0 or num_tris == 0:
        return np.zeros((num_strands,), dtype=np.int32), np.zeros((num_strands, 3), dtype=np.float64)

    k = min(24, num_tris)
    if spatial_grid is None:
        centroids = (verts_rest[tris[:, 0]] + verts_rest[tris[:, 1]] + verts_rest[tris[:, 2]]) / 3.0
        SpatialPointGrid = _get_spatial_grid_cls()
        spatial_grid = SpatialPointGrid(centroids)
    _, cand_idx = spatial_grid.query(roots_np, k=k, sort_results=False)

    best_tri = np.zeros((num_strands,), dtype=np.int32)
    best_bary = np.zeros((num_strands, 3), dtype=np.float64)
    chunk = 2048
    for start in range(0, num_strands, chunk):
        end = min(start + chunk, num_strands)
        c_idx = cand_idx[start:end]
        t_verts = tris[c_idx]
        v0 = verts_rest[t_verts[..., 0]]
        v1 = verts_rest[t_verts[..., 1]]
        v2 = verts_rest[t_verts[..., 2]]
        pts = roots_np[start:end, None, :]
        dist2, w0, w1, w2 = _closest_point_on_triangles_batch(pts, v0, v1, v2)
        pick = np.argmin(dist2, axis=1)
        ar = np.arange(end - start)
        best_tri[start:end] = c_idx[ar, pick]
        best_bary[start:end, 0] = w0[ar, pick]
        best_bary[start:end, 1] = w1[ar, pick]
        best_bary[start:end, 2] = w2[ar, pick]
    return best_tri, best_bary


def _triangle_frames(verts, tris_sel):
    import numpy as np

    v0 = verts[tris_sel[:, 0]]
    v1 = verts[tris_sel[:, 1]]
    v2 = verts[tris_sel[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    t_len = np.linalg.norm(e1, axis=-1, keepdims=True)
    t_vec = np.where(t_len > 1e-8, e1 / np.where(t_len > 1e-8, t_len, 1.0), np.array([1.0, 0.0, 0.0]))
    n_raw = np.cross(e1, e2)
    n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
    n_vec = np.where(n_len > 1e-8, n_raw / np.where(n_len > 1e-8, n_len, 1.0), np.array([0.0, 1.0, 0.0]))
    b_vec = np.cross(n_vec, t_vec)
    b_len = np.linalg.norm(b_vec, axis=-1, keepdims=True)
    b_vec = np.where(b_len > 1e-8, b_vec / np.where(b_len > 1e-8, b_len, 1.0), np.array([0.0, 0.0, 1.0]))
    return v0, v1, v2, t_vec, b_vec, n_vec


def _triangle_frames_f32(verts_f32, tris_sel):
    import numpy as np

    eps = np.float32(1e-8)
    one = np.float32(1.0)
    v0 = verts_f32[tris_sel[:, 0]]
    v1 = verts_f32[tris_sel[:, 1]]
    v2 = verts_f32[tris_sel[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    t_len = np.linalg.norm(e1, axis=-1, keepdims=True)
    t_vec = np.where(t_len > eps, e1 / np.where(t_len > eps, t_len, one), np.array([1.0, 0.0, 0.0], dtype=np.float32))
    n_raw = np.cross(e1, e2)
    n_len = np.linalg.norm(n_raw, axis=-1, keepdims=True)
    n_vec = np.where(n_len > eps, n_raw / np.where(n_len > eps, n_len, one), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    b_vec = np.cross(n_vec, t_vec)
    b_len = np.linalg.norm(b_vec, axis=-1, keepdims=True)
    b_vec = np.where(b_len > eps, b_vec / np.where(b_len > eps, b_len, one), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return v0, v1, v2, t_vec, b_vec, n_vec


def _prim_xform_might_be_time_varying(prim):
    from pxr import Sdf, UsdGeom

    curr = prim
    while curr and curr.GetPath() != Sdf.Path.absoluteRootPath:
        xf = UsdGeom.Xformable(curr)
        if xf and xf.TransformMightBeTimeVarying():
            return True
        curr = curr.GetParent()
    return False


def _deform_bound_strands_to_local(
    verts_f32,
    tris_sel,
    bary_f32,
    coords_f32,
    inv_world_mat4,
    uniform_segs=0,
    strand_of_vert=None,
):
    import numpy as np

    v0, v1, v2, t_d, b_d, n_d = _triangle_frames_f32(verts_f32, tris_sel)
    attach = bary_f32[:, 0:1] * v0 + bary_f32[:, 1:2] * v1 + bary_f32[:, 2:3] * v2

    inv_m = np.asarray(inv_world_mat4, dtype=np.float32)
    rot3 = inv_m[:3, :3]
    trans3 = inv_m[3, :3]
    attach_l = attach @ rot3 + trans3
    t_l = t_d @ rot3
    b_l = b_d @ rot3
    n_l = n_d @ rot3

    if uniform_segs > 0:
        n_strands = len(tris_sel)
        coords_3d = coords_f32.reshape(n_strands, uniform_segs, 3)
        local_pts = (
            attach_l[:, None, :]
            + coords_3d[:, :, 0:1] * t_l[:, None, :]
            + coords_3d[:, :, 1:2] * b_l[:, None, :]
            + coords_3d[:, :, 2:3] * n_l[:, None, :]
        ).reshape(-1, 3)
    else:
        local_pts = (
            attach_l[strand_of_vert]
            + coords_f32[:, 0:1] * t_l[strand_of_vert]
            + coords_f32[:, 1:2] * b_l[strand_of_vert]
            + coords_f32[:, 2:3] * n_l[strand_of_vert]
        )
    return np.ascontiguousarray(local_pts, dtype=np.float32)


def persist_surface_binding(curves_prim, mesh_prim, tris_sel, bary, c_t, c_b, c_n):
    """Persist barycentric surface-binding metadata on BasisCurves for downstream Pose/Character nodes."""
    import numpy as np
    from pxr import Sdf, Vt

    curves_prim.CreateRelationship('sublayer:surfaceBinding:mesh', custom=True).SetTargets([mesh_prim.GetPath()])
    ct_flat = np.asarray(c_t, dtype=np.float32).reshape(-1, 1)
    cb_flat = np.asarray(c_b, dtype=np.float32).reshape(-1, 1)
    cn_flat = np.asarray(c_n, dtype=np.float32).reshape(-1, 1)
    for name, value_type, value in (
        ('triangles', Sdf.ValueTypeNames.IntArray, Vt.IntArray.FromNumpy(np.asarray(tris_sel, dtype=np.int32).reshape(-1))),
        ('barycentric', Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray.FromNumpy(np.asarray(bary, dtype=np.float32).reshape(-1, 3))),
        ('coordinates', Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray.FromNumpy(np.concatenate((ct_flat, cb_flat, cn_flat), axis=1))),
    ):
        curves_prim.CreateAttribute('sublayer:surfaceBinding:' + name, value_type, custom=True).Set(value)


def _decompose_rot_scale(mat4):
    """Extract proper 3D rotation matrix and uniform scale from a row-vector Gf.Matrix4d."""
    import numpy as np
    from pxr import Gf

    m3 = np.asarray(mat4, dtype=np.float64)[:3, :3]
    det = float(np.linalg.det(m3))
    scale = abs(det) ** (1.0 / 3.0) if abs(det) > 1e-24 else 1.0
    u, _, vt = np.linalg.svd(m3)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1.0
        rot = u @ vt
    out = Gf.Matrix4d(
        float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), 0.0,
        float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), 0.0,
        float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    return out, float(scale)


def align_animation_to_skeleton(
    stage,
    anim_prim,
    target_skel,
    dest_path,
    *,
    mode='clip',
    pose_time=0.0,
    source_stage=None,
    time_scale=1.0,
    only_if_transform_needed=False,
):
    """Align a UsdSkel.Animation's up-axis orientation and unit scale to target_skel.

    Returns (bound_anim_prim, created_new).
    """
    from pxr import Gf, Usd, UsdGeom, UsdSkel

    src_stage = source_stage if source_stage is not None else stage
    src_xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    anim_world = src_xc.GetLocalToWorldTransform(anim_prim)
    if src_stage != stage:
        src_up = str(UsdGeom.GetStageUpAxis(src_stage) or 'Y').upper()
        src_mpu = float(UsdGeom.GetStageMetersPerUnit(src_stage) or 1.0)
        conv = Gf.Matrix4d().SetScale(src_mpu)
        if src_up == 'Z':
            conv = conv * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -90.0))
        anim_world = anim_world * conv

    dst_xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    skel_world = dst_xc.GetLocalToWorldTransform(target_skel)

    r_anim, s_anim = _decompose_rot_scale(anim_world)
    r_skel, s_skel = _decompose_rot_scale(skel_world)
    rot_delta = r_anim * r_skel.GetInverse()
    scale_ratio = (s_anim / s_skel) if (s_anim > 1e-8 and s_skel > 1e-8) else 1.0
    needs_rot = any(
        abs(rot_delta[r][c] - (1.0 if r == c else 0.0)) > 1e-4
        for r in range(3)
        for c in range(3)
    )
    needs_scale = abs(scale_ratio - 1.0) > 1e-4

    if (
        mode == 'clip'
        and not needs_rot
        and not needs_scale
        and (only_if_transform_needed or ((source_stage is None or source_stage == stage) and abs(float(time_scale) - 1.0) < 1e-6))
    ):
        return anim_prim, False

    src_anim = UsdSkel.Animation(anim_prim)
    dest_anim = UsdSkel.Animation.Define(stage, dest_path)
    src_joints = list(src_anim.GetJointsAttr().Get() or [])
    if src_joints:
        dest_anim.CreateJointsAttr().Set(src_joints)
        topo = UsdSkel.Topology(src_joints)
        root_indices = {i for i in range(len(src_joints)) if topo.GetParent(i) < 0}
    else:
        root_indices = set()

    def _xform_joint_array(xforms):
        if not xforms or (not needs_rot and not needs_scale):
            return xforms
        out = []
        for i, mat in enumerate(xforms):
            m = Gf.Matrix4d(mat)
            if needs_scale:
                tr = m.ExtractTranslation()
                m.SetTranslateOnly(Gf.Vec3d(tr[0] * scale_ratio, tr[1] * scale_ratio, tr[2] * scale_ratio))
            if needs_rot and i in root_indices:
                m = m * rot_delta
            out.append(m)
        return out

    pose_cache = UsdSkel.Cache()
    anim_query = pose_cache.GetAnimQuery(src_anim)
    bs_attr = src_anim.GetBlendShapesAttr()
    bw_attr = src_anim.GetBlendShapeWeightsAttr()
    bs = bs_attr.Get() if bs_attr else None
    if bs:
        dest_anim.CreateBlendShapesAttr().Set(bs)

    if mode == 'pose':
        if anim_query:
            local_xforms = anim_query.ComputeJointLocalTransforms(float(pose_time))
            if not local_xforms:
                local_xforms = anim_query.ComputeJointLocalTransforms(Usd.TimeCode.Default())
            if local_xforms:
                dest_anim.SetTransforms(_xform_joint_array(local_xforms), Usd.TimeCode.Default())
        if bw_attr and bw_attr.HasAuthoredValue():
            bw = bw_attr.Get(float(pose_time))
            if bw is None:
                bw = bw_attr.Get()
            if bw is not None:
                dest_anim.CreateBlendShapeWeightsAttr().Set(bw)
    else:
        samples = list(anim_query.GetJointTransformTimeSamples()) if anim_query else []
        if samples:
            for tc_val in samples:
                local_xforms = anim_query.ComputeJointLocalTransforms(float(tc_val))
                if local_xforms:
                    dest_anim.SetTransforms(
                        _xform_joint_array(local_xforms),
                        Usd.TimeCode(float(tc_val) * float(time_scale)),
                    )
        elif anim_query:
            local_xforms = anim_query.ComputeJointLocalTransforms(Usd.TimeCode.Default())
            if local_xforms:
                dest_anim.SetTransforms(_xform_joint_array(local_xforms), Usd.TimeCode.Default())
        if bw_attr and bw_attr.HasAuthoredValue():
            dst_bw = dest_anim.CreateBlendShapeWeightsAttr()
            bw_samples = list(bw_attr.GetTimeSamples() or [])
            if bw_samples:
                for btc in bw_samples:
                    val = bw_attr.Get(btc)
                    if val is not None:
                        dst_bw.Set(val, Usd.TimeCode(float(btc) * float(time_scale)))
            else:
                val = bw_attr.Get()
                if val is not None:
                    dst_bw.Set(val)

    return dest_anim.GetPrim(), True


def _apply_surface_bound_groom(curves_prim, head_mesh_prim, timecodes, xform_cache, skin_entry, surface_cache=None):
    import numpy as np
    from pxr import Usd, UsdGeom, Vt

    curves = UsdGeom.BasisCurves(curves_prim)
    counts = curves.GetCurveVertexCountsAttr().Get()
    pts_rest_vt = curves.GetPointsAttr().Get(Usd.TimeCode.Default())
    if not pts_rest_vt:
        pts_rest_vt = curves.GetPointsAttr().Get()
    if not counts or not pts_rest_vt:
        return

    counts_np = np.asarray(counts, dtype=np.int32)
    total_verts = int(np.sum(counts_np))
    pts_rest_local = np.asarray(pts_rest_vt, dtype=np.float64)
    if pts_rest_local.shape[0] < total_verts or len(counts_np) == 0:
        return
    pts_rest_local = pts_rest_local[:total_verts]

    if surface_cache is not None and 'tris' in surface_cache:
        tris = surface_cache['tris']
        verts_rest = surface_cache['verts_rest']
        spatial_grid = surface_cache['spatial_grid']
    else:
        tris = _triangulate_mesh_indices(head_mesh_prim)
        if tris.shape[0] == 0:
            return
        verts_rest = _evaluate_mesh_world_points(head_mesh_prim, Usd.TimeCode.Default(), xform_cache, skin_entry, rest_only=False)
        if verts_rest.shape[0] == 0:
            return
        centroids = (verts_rest[tris[:, 0]] + verts_rest[tris[:, 1]] + verts_rest[tris[:, 2]]) / 3.0
        SpatialPointGrid = _get_spatial_grid_cls()
        spatial_grid = SpatialPointGrid(centroids)
        if surface_cache is not None:
            surface_cache['tris'] = tris
            surface_cache['verts_rest'] = verts_rest
            surface_cache['spatial_grid'] = spatial_grid
            surface_cache.setdefault('verts_def', {})
    if tris.shape[0] == 0 or verts_rest.shape[0] == 0:
        return

    xform_cache.SetTime(Usd.TimeCode.Default())
    curves_world_rest = xform_cache.GetLocalToWorldTransform(curves_prim)
    rest_mat = np.asarray(curves_world_rest, dtype=np.float64)
    pts_world_rest = pts_rest_local @ rest_mat[:3, :3] + rest_mat[3, :3]

    root_offsets = np.zeros(len(counts_np), dtype=np.int32)
    if len(counts_np) > 1:
        root_offsets[1:] = np.cumsum(counts_np[:-1])
    roots_rest = pts_world_rest[root_offsets]

    tri_idx, bary = _bind_roots_to_triangles(roots_rest, verts_rest, tris, spatial_grid=spatial_grid)
    tris_sel = tris[tri_idx]

    v0_r, v1_r, v2_r, t_r, b_r, n_r = _triangle_frames(verts_rest, tris_sel)
    attach_rest = bary[:, 0:1] * v0_r + bary[:, 1:2] * v1_r + bary[:, 2:3] * v2_r

    strand_of_vert = np.repeat(np.arange(len(counts_np), dtype=np.int32), counts_np)
    rel_rest = pts_world_rest - attach_rest[strand_of_vert]
    c_t = np.sum(rel_rest * t_r[strand_of_vert], axis=-1, keepdims=True)
    c_b = np.sum(rel_rest * b_r[strand_of_vert], axis=-1, keepdims=True)
    c_n = np.sum(rel_rest * n_r[strand_of_vert], axis=-1, keepdims=True)

    persist_surface_binding(curves_prim, head_mesh_prim, tris_sel, bary, c_t, c_b, c_n)

    _clear_curve_reset_xform_stack(curves_prim, xform_cache)

    bary_f32 = np.ascontiguousarray(bary, dtype=np.float32)
    coords_f32 = np.concatenate(
        (
            np.asarray(c_t, dtype=np.float32).reshape(-1, 1),
            np.asarray(c_b, dtype=np.float32).reshape(-1, 1),
            np.asarray(c_n, dtype=np.float32).reshape(-1, 1),
        ),
        axis=1,
    )
    uniform_segs = int(counts_np[0]) if len(counts_np) > 0 and bool(np.all(counts_np == counts_np[0])) else 0
    static_inv_xf = None if _prim_xform_might_be_time_varying(curves_prim) else xform_cache.GetLocalToWorldTransform(curves_prim).GetInverse()

    pts_attr = curves.GetPointsAttr()
    verts_def_cache = surface_cache['verts_def'] if surface_cache is not None else {}
    for tc in timecodes:
        tc_key = ('default' if tc.IsDefault() else float(tc.GetValue())) if hasattr(tc, 'IsDefault') else float(tc)
        if tc_key in verts_def_cache:
            verts_def_f32 = verts_def_cache[tc_key]
        else:
            verts_def = _evaluate_mesh_world_points(head_mesh_prim, tc, xform_cache, skin_entry, rest_only=False)
            verts_def_f32 = np.asarray(verts_def, dtype=np.float32)
            verts_def_cache[tc_key] = verts_def_f32
        if verts_def_f32.shape[0] != verts_rest.shape[0]:
            continue
        if static_inv_xf is not None:
            inv_xf = static_inv_xf
        else:
            xform_cache.SetTime(tc)
            inv_xf = xform_cache.GetLocalToWorldTransform(curves_prim).GetInverse()
        pts_local_def = _deform_bound_strands_to_local(
            verts_def_f32, tris_sel, bary_f32, coords_f32, inv_xf,
            uniform_segs=uniform_segs, strand_of_vert=strand_of_vert,
        )
        pts_attr.Set(Vt.Vec3fArray.FromNumpy(pts_local_def), tc)


def groom_xform_only_changes(prev_graph, next_graph, live_grooms):
    """Return changed joint-attachment rules when only their offsets changed."""
    if not isinstance(prev_graph, dict) or not isinstance(next_graph, dict) or not live_grooms:
        return None
    target_id = next_graph.get('targetNodeId')
    if not target_id or prev_graph.get('targetNodeId') != target_id:
        return None
    if any(
        prev_graph.get(k) != next_graph.get(k)
        for k in set(prev_graph.keys()) | set(next_graph.keys())
        if k != 'nodes'
    ):
        return None
    prev_nodes = prev_graph.get('nodes')
    next_nodes = next_graph.get('nodes')
    if not isinstance(prev_nodes, list) or not isinstance(next_nodes, list) or len(prev_nodes) != len(next_nodes):
        return None

    changed_grooms = []
    for pn, nn in zip(prev_nodes, next_nodes):
        if pn == nn:
            continue
        if (
            not isinstance(pn, dict)
            or not isinstance(nn, dict)
            or pn.get('id') != nn.get('id')
            or pn.get('operation') != 'character'
            or nn.get('operation') != 'character'
        ):
            return None
        if any(pn.get(k) != nn.get(k) for k in set(pn.keys()) | set(nn.keys()) if k != 'character'):
            return None
        pc = pn.get('character') or {}
        nc = nn.get('character') or {}
        if any(
            pc.get(k) != nc.get(k)
            for k in set(pc.keys()) | set(nc.keys())
            if k != 'jointAttachments'
        ):
            return None
        node_id = nn.get('id')

        pjs = pc.get('jointAttachments') or []
        njs = nc.get('jointAttachments') or []
        if len(pjs) != len(njs):
            return None
        for pj, nj in zip(pjs, njs):
            if pj == nj:
                continue
            if not isinstance(pj, dict) or not isinstance(nj, dict):
                return None
            if pj.get('id') != nj.get('id') or not nj.get('enabled', True):
                return None
            allowed = {'offsetTranslation', 'offsetRotation', 'offsetScale', 'offsetPivot', 'forwardAxis', 'upAxis'}
            for k in set(pj.keys()) | set(nj.keys()):
                if k not in allowed and pj.get(k) != nj.get(k):
                    return None
            if ('joint', node_id, nj.get('id')) not in live_grooms:
                return None
            changed_grooms.append(('joint', node_id, nj.get('id'), nj))

    # A later Pose or Character can author stronger attachment transforms
    # using another joint pose. Recompose those opinions after an offset edit.
    downstream = set()
    pending = {node_id for _, node_id, _, _ in changed_grooms}
    while pending:
        pending = {edge['target'] for edge in next_graph.get('edges', [])
                   if edge['source'] in pending and edge['target'] not in downstream}
        downstream.update(pending)
    if any(n.get('id') in downstream and (
        n.get('operation') == 'pose' or (n.get('character') or {}).get('animationOverrides')
        or (n.get('character') or {}).get('skeletonMerges')
    ) for n in next_nodes):
        return None
    return changed_grooms or None


def apply_live_groom_xforms(changed_grooms, live_grooms):
    """Apply updated joint-attachment transforms in-place and return [(prim_path, [(tc, mat), ...])]."""
    prim_updates = []
    for item in changed_grooms:
        _, node_id, rule_id, nj = item
        entry = live_grooms.get(('joint', node_id, rule_id))
        if not entry:
            continue
        offset_mat = _joint_attachment_offset(nj)
        for pe in entry.get('prim_entries') or []:
            mat_op = pe['mat_op']
            pre_mat = pe.get('pre_mat')
            eff_offset = (pre_mat * offset_mat) if pre_mat is not None else offset_mat
            pe['joint_space_attr'].Set(eff_offset * pe['mirror_basis'])
            tc_mats = []
            for tc, post_mat in pe['samples']:
                local_mat = eff_offset * post_mat
                mat_op.Set(local_mat, tc)
                tc_mats.append((tc, local_mat))
            prim_updates.append((pe['prim_path'], tc_mats))
        for ee in entry.get('exploded_entries') or []:
            from pxr import Gf, Usd, UsdGeom
            ex_offset = _joint_attachment_offset({
                **nj,
                'offsetTranslation': [0.0, 0.0, 0.0],
                'offsetPivot': [0.0, 0.0, 0.0],
            }) * ee['joint_rot_scale']
            ee['mat_op'].Set(ex_offset)
            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
            bbox = bbox_cache.ComputeWorldBound(ee['dup_prim'])
            rng = bbox.ComputeAlignedRange()
            ex_x, ex_y, ex_z = ee['explode_pos']
            if not rng.IsEmpty():
                bcenter = (rng.GetMin() + rng.GetMax()) * 0.5
                shift_mat = Gf.Matrix4d(1.0).SetTranslate(
                    Gf.Vec3d(ex_x - float(bcenter[0]), ex_y - float(bcenter[1]), ex_z - float(bcenter[2]))
                )
                place_mat = ex_offset * shift_mat
            else:
                place_mat = ex_offset * Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(ex_x, ex_y, ex_z))
            ee['mat_op'].Set(place_mat)
            prim_updates.append((ee['prim_path'], [(Usd.TimeCode.Default(), place_mat)]))
    return prim_updates


def _closest_triangles_gpu(query_pts_f32, mesh_verts_f32, mesh_tris_i32):
    """Fast GPU BVH closest-triangle + barycentric query via NVIDIA Warp (~5ms for 200k verts).

    Returns `(tri_idx_i32, bary_f64)` or `None` if Warp/CUDA is unavailable.
    """
    import numpy as np
    try:
        import cloth_kernels as ck
        wp, dev = ck.get_warp()
        if wp is None or not str(dev).startswith("cuda"):
            return None

        if not hasattr(_closest_triangles_gpu, "_kernel"):
            @wp.kernel
            def _query_closest_tri_kernel(
                mesh_id: wp.uint64,
                pts: wp.array(dtype=wp.vec3),
                max_dist: float,
                out_face: wp.array(dtype=int),
                out_bary: wp.array(dtype=wp.vec3),
            ):
                i = wp.tid()
                p = pts[i]
                res = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
                if res.result:
                    out_face[i] = res.face
                    u = res.u
                    v = res.v
                    w = 1.0 - u - v
                    out_bary[i] = wp.vec3(u, v, w)
                else:
                    out_face[i] = -1
                    out_bary[i] = wp.vec3(1.0, 0.0, 0.0)

            _closest_triangles_gpu._kernel = _query_closest_tri_kernel

        n_q = int(query_pts_f32.shape[0])
        if n_q == 0 or mesh_tris_i32.shape[0] == 0:
            return np.zeros((n_q,), dtype=np.int32), np.zeros((n_q, 3), dtype=np.float64)

        bmin = mesh_verts_f32.min(axis=0)
        bmax = mesh_verts_f32.max(axis=0)
        qmin = query_pts_f32.min(axis=0)
        qmax = query_pts_f32.max(axis=0)
        diag = float(np.linalg.norm(np.maximum(bmax, qmax) - np.minimum(bmin, qmin)))
        max_dist = max(diag * 4.0, 1.0e4)

        wp_verts = wp.array(np.ascontiguousarray(mesh_verts_f32, dtype=np.float32), dtype=wp.vec3, device=dev)
        wp_idx = wp.array(np.ascontiguousarray(mesh_tris_i32.reshape(-1), dtype=np.int32), dtype=int, device=dev)
        wp_mesh = wp.Mesh(points=wp_verts, indices=wp_idx)
        wp_q = wp.array(np.ascontiguousarray(query_pts_f32, dtype=np.float32), dtype=wp.vec3, device=dev)
        wp_face = wp.zeros(n_q, dtype=int, device=dev)
        wp_bary = wp.zeros(n_q, dtype=wp.vec3, device=dev)

        wp.launch(
            _closest_triangles_gpu._kernel,
            dim=n_q,
            inputs=[wp_mesh.id, wp_q, max_dist, wp_face, wp_bary],
            device=dev,
        )
        faces_np = wp_face.numpy().astype(np.int32, copy=False)
        if np.any(faces_np < 0):
            return None
        bary_np = wp_bary.numpy().astype(np.float64, copy=False)
        return faces_np, bary_np
    except Exception:
        return None


def _combine_transferred_weights_vectorized(tri_verts, barycentric, indices, weights, influence_limit):
    """Vectorized merge + top-K normalization of barycentric joint weights (~50ms for 200k verts)."""
    import numpy as np

    n_cloth = int(tri_verts.shape[0])
    per_v = int(indices.shape[1])
    m = 3 * per_v
    result_indices = np.zeros((n_cloth, influence_limit), dtype=np.int32)
    result_weights = np.zeros((n_cloth, influence_limit), dtype=np.float32)

    chunk = 32768
    for start in range(0, n_cloth, chunk):
        end = min(start + chunk, n_cloth)
        c = end - start
        tv = tri_verts[start:end]  # (c, 3)
        b = np.maximum(barycentric[start:end], 0.0).astype(np.float64, copy=False)  # (c, 3)

        # Gather (c, 3, per_v) -> (c, m)
        c_idx = indices[tv].reshape(c, m).astype(np.int32, copy=False)
        c_w = (weights[tv].astype(np.float64, copy=False) * b[:, :, None]).reshape(c, m)

        # Sort by joint index within each row so duplicate joint indices are adjacent
        order = np.argsort(c_idx, axis=1, kind='mergesort')
        ar = np.arange(c)[:, None]
        s_idx = c_idx[ar, order]
        s_w = c_w[ar, order]

        # Merge adjacent duplicate joint indices into the first slot of each run (m <= 24 typically)
        for col in range(m - 1, 0, -1):
            same = s_idx[:, col] == s_idx[:, col - 1]
            if np.any(same):
                s_w[same, col - 1] += s_w[same, col]
                s_w[same, col] = 0.0

        # Sort descending by weight, tie-breaking ascending by joint index
        # Use stable sort on index first (already sorted ascending!), then descending on weight
        # Negating s_w gives largest weights first while preserving ascending s_idx order for ties.
        w_order = np.argsort(-s_w, axis=1, kind='mergesort')
        top_k = w_order[:, :influence_limit]
        top_idx = s_idx[ar, top_k]
        top_w = s_w[ar, top_k]

        totals = top_w.sum(axis=1)
        if np.any(totals <= 0.0):
            bad_v = int(start + np.flatnonzero(totals <= 0.0)[0])
            raise ValueError(f"Body surface has no weights near clothing vertex {bad_v}")
        norm_w = (top_w / totals[:, None]).astype(np.float32, copy=False)
        # Zero-weight slots keep index 0 cleanly
        zero_mask = top_w <= 0.0
        if np.any(zero_mask):
            top_idx = np.where(zero_mask, 0, top_idx)

        result_indices[start:end] = top_idx
        result_weights[start:end] = norm_w

    return result_indices, result_weights


def _transfer_character_clothing_weights(stage, root, body_path, clothing, transfer_frame=None, transfer_mode="surface"):
    import time as _time
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

    t0 = _time.perf_counter()
    body = stage.GetPrimAtPath(body_path)
    if not body or not body.IsA(UsdGeom.Mesh) or body == clothing:
        raise ValueError(f"Choose a weighted body mesh distinct from {clothing.GetPath()}")
    body_binding = UsdSkel.BindingAPI(body)
    skeleton = body_binding.GetInheritedSkeleton()
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
    skin = cache.GetSkinningQuery(body)
    if not skeleton or not skin or not skin.HasJointInfluences():
        raise ValueError(f"Body mesh has no usable skeleton weights: {body_path}")

    tc = Usd.TimeCode(float(transfer_frame)) if transfer_frame is not None else Usd.TimeCode(stage.GetStartTimeCode())
    body_points = UsdGeom.Mesh(body).GetPointsAttr().Get(tc) or UsdGeom.Mesh(body).GetPointsAttr().Get()
    clothing_points = UsdGeom.Mesh(clothing).GetPointsAttr().Get(tc) or UsdGeom.Mesh(clothing).GetPointsAttr().Get()
    if not body_points or not clothing_points:
        raise ValueError("Weight transfer requires points on both meshes")
    joint_order = skin.GetJointOrder() or skeleton.GetJointsAttr().Get()
    influences = skin.ComputeVaryingJointInfluences(len(body_points))
    if not joint_order or not influences:
        raise ValueError(f"Cannot resolve skinning influences on {body_path}")
    per_vertex = skin.GetNumInfluencesPerComponent()
    indices, weights = (np.asarray(values).reshape(len(body_points), per_vertex) for values in influences)
    if (np.any(indices < 0) or np.any(indices >= len(joint_order)) or
            not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError(f"Invalid skinning influences on {body_path}")

    # Evaluate the skeleton's current pose at tc so weight transfer projects onto
    # the posed body surface and sets that current pose as the clothing's rest pose.
    skel_query = cache.GetSkelQuery(skeleton)
    transfer_joints = skel_query.GetJointOrder() if skel_query else None
    transfer_pose = skel_query.ComputeJointLocalTransforms(tc) if skel_query else None
    if not transfer_joints or not transfer_pose or len(transfer_joints) != len(transfer_pose):
        raise ValueError(f"Cannot record the character pose for clothing weight transfer: {body_path}")
    skeleton_xforms = skel_query.ComputeSkinningTransforms(tc)
    skin_xforms = skeleton_xforms
    if skin_xforms:
        mapper = skin.GetJointMapper()
        if mapper and not mapper.IsIdentity():
            remapped = Vt.Matrix4dArray(len(joint_order))
            if not mapper.RemapTransforms(skin_xforms, remapped):
                raise ValueError(f"Cannot map body joint transforms for clothing transfer: {body_path}")
            skin_xforms = remapped
    skin_mats = np.asarray(skin_xforms, dtype=np.float64) if skin_xforms else None
    has_pose = (
        skin_mats is not None
        and skin_mats.ndim == 3
        and len(skin_mats) == len(joint_order)
        and not np.allclose(skin_mats, np.eye(4, dtype=np.float64), atol=1e-6)
    )

    xforms = UsdGeom.XformCache(tc)
    body_world = xforms.GetLocalToWorldTransform(body)
    if abs(body_world.GetDeterminant()) < 1e-12:
        raise ValueError(f"Body mesh transform is singular: {body_path}")
    clothing_world = xforms.GetLocalToWorldTransform(clothing)
    body_bind = skin.GetGeomBindTransform()
    if has_pose:
        skel_world = xforms.GetLocalToWorldTransform(skeleton.GetPrim())
        if abs(skel_world.GetDeterminant()) >= 1e-12:
            clothing_bind = clothing_world * skel_world.GetInverse()
        else:
            clothing_bind = (clothing_world * body_world.GetInverse()) * body_bind
    else:
        clothing_bind = (clothing_world * body_world.GetInverse()) * body_bind

    # Vectorized transform (200x faster than Python Gf.Vec3d loop)
    cloth_pts_np = np.asarray(clothing_points, dtype=np.float64)
    c_mat = np.asarray(clothing_bind, dtype=np.float64)
    clothing_surface = cloth_pts_np @ c_mat[:3, :3] + c_mat[3, :3]
    if has_pose:
        posed_body_pts = Vt.Vec3fArray(body_points)
        if not skin.ComputeSkinnedPoints(skeleton_xforms, posed_body_pts, tc):
            raise ValueError(f"Cannot evaluate the posed clothing transfer body: {body_path}")
        body_surface = np.asarray(posed_body_pts, dtype=np.float64)
    else:
        body_pts_np = np.asarray(body_points, dtype=np.float64)
        b_mat = np.asarray(body_bind, dtype=np.float64)
        body_surface = body_pts_np @ b_mat[:3, :3] + b_mat[3, :3]

    triangles = _triangulate_mesh_indices(body)
    if not len(triangles) or np.any(triangles < 0) or np.any(triangles >= len(body_points)):
        raise ValueError(f"Body mesh has invalid face topology: {body_path}")
    points = body_surface[triangles]
    triangles = triangles[np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) > 1e-14]
    if not len(triangles) or not np.isfinite(body_surface).all() or not np.isfinite(clothing_surface).all():
        raise ValueError("Weight transfer requires finite points and a nondegenerate body surface")

    mode = "voxelHeat" if str(transfer_mode or "").strip() == "voxelHeat" else "surface"

    # Per-item cache lookup (reuses transferred weights across edits in <1ms)
    wt_cache_key = None
    try:
        import prim_item_cache as _pic
        pose_fp = (
            hashlib.sha256(skin_mats.astype(np.float32).tobytes()).hexdigest()[:24]
            if has_pose
            else "rest"
        )
        dep_fp = _pic.fingerprint_prims(
            stage,
            [str(body.GetPath()), str(clothing.GetPath())],
            include_skel=True,
            frame=float(tc.GetValue()) if not tc.IsDefault() else None,
        )
        wt_cache_key = _pic.make_item_key(
            "weight_transfer_v2",
            str(clothing.GetPath()),
            {"body": str(body.GetPath()), "skel": str(skeleton.GetPath()), "n_j": len(joint_order),
             "pose": pose_fp, "mode": mode, "bindPoseVersion": 2},
            dep_fp,
        )
        cached_wt = _pic.get_cached_layer("weight_transfer_v2", wt_cache_key)
        if cached_wt is not None:
            _pic.attach_cached_layer(stage, cached_wt)
            return body, skeleton.GetPrim()
    except Exception:
        wt_cache_key = None

    influence_limit = min(8, len(joint_order))
    result_indices = None
    result_weights = None
    if mode == "voxelHeat":
        report_status(f"Transferring skin weights via Voxel Heat ({len(clothing_points):,} verts)...")
        try:
            from voxel_weight_transfer import transfer_weights_voxel_heat_gpu
            vh_res = transfer_weights_voxel_heat_gpu(
                clothing_surface.astype(np.float32, copy=False),
                body_surface.astype(np.float32, copy=False),
                triangles.astype(np.int32, copy=False),
                indices.astype(np.int32, copy=False),
                weights.astype(np.float32, copy=False),
                influence_limit,
            )
            if vh_res is not None:
                result_indices, result_weights = vh_res
        except Exception:
            result_indices = None
            result_weights = None

    if result_indices is None or result_weights is None:
        report_status(f"Transferring skin weights ({len(clothing_points):,} verts)...")
        gpu_res = _closest_triangles_gpu(
            clothing_surface.astype(np.float32, copy=False),
            body_surface.astype(np.float32, copy=False),
            triangles.astype(np.int32, copy=False),
        )
        if gpu_res is not None:
            nearest, barycentric = gpu_res
        else:
            nearest, barycentric = _bind_roots_to_triangles(clothing_surface, body_surface, triangles)

        result_indices, result_weights = _combine_transferred_weights_vectorized(
            triangles[nearest], barycentric, indices, weights, influence_limit
        )

    # When the character is posed at transfer time, inversely skin the clothing vertices
    # back to skeleton bind space so that skinning at the current pose lands exactly on
    # the clothing's current positions (making the current pose the clothing's rest pose).
    rest_local_pts = None
    rest_local_normals = None
    if has_pose and abs(clothing_bind.GetDeterminant()) >= 1e-12:
        n_verts = len(clothing_surface)
        p_bind = np.empty_like(clothing_surface)
        c_inv = np.asarray(clothing_bind.GetInverse(), dtype=np.float64)

        normals_attr = UsdGeom.Mesh(clothing).GetNormalsAttr()
        src_normals = normals_attr.Get(tc) or normals_attr.Get() if normals_attr else None
        has_vertex_normals = (
            src_normals is not None
            and len(src_normals) == n_verts
            and UsdGeom.Mesh(clothing).GetNormalsInterpolation() == UsdGeom.Tokens.vertex
        )
        n_bind = None
        if has_vertex_normals:
            n_local = np.asarray(src_normals, dtype=np.float64)
            # Transform normals from clothing local space into skeleton space
            n_skel = n_local @ np.linalg.inv(c_mat[:3, :3]).T
            n_bind = np.empty_like(n_skel)

        chunk_size = 32768
        for start in range(0, n_verts, chunk_size):
            end = min(start + chunk_size, n_verts)
            idx_c = result_indices[start:end]
            w_c = result_weights[start:end].astype(np.float64, copy=False)
            # Blended 4x4 row-vector skinning matrix per vertex: M_i = sum_k w_{i,k} * skin_mats[j_{i,k}]
            M_c = np.einsum('nk,nkij->nij', w_c, skin_mats[idx_c])
            A = M_c[:, :3, :3]
            t = M_c[:, 3, :3]
            rhs = clothing_surface[start:end] - t
            det = np.linalg.det(A)
            good = np.abs(det) > 1e-6
            pb = clothing_surface[start:end].copy()
            if np.any(good):
                # Solve p_bind @ A = rhs  <=>  A^T @ p_bind^T = rhs^T
                pb[good] = np.linalg.solve(
                    np.swapaxes(A[good], 1, 2),
                    rhs[good, :, None],
                )[:, :, 0]
            p_bind[start:end] = pb
            if n_bind is not None:
                nb = n_skel[start:end].copy()
                if np.any(good):
                    # Forward normal transform: n_posed = n_bind @ inv(A)^T  =>  n_bind = n_posed @ A^T
                    nb[good] = np.einsum('ni,nji->nj', n_skel[start:end][good], A[good])
                n_bind[start:end] = nb

        rest_local_pts = (p_bind @ c_inv[:3, :3] + c_inv[3, :3]).astype(np.float32)
        if n_bind is not None:
            n_rest_local = n_bind @ np.linalg.inv(c_inv[:3, :3]).T
            lens = np.linalg.norm(n_rest_local, axis=1, keepdims=True)
            n_rest_local = np.where(lens > 1e-8, n_rest_local / np.maximum(lens, 1e-8), n_rest_local)
            rest_local_normals = n_rest_local.astype(np.float32)

    # Author into a sparse layer so it can be cached by prim_item_cache
    wt_layer = Sdf.Layer.CreateAnonymous("weight_transfer_item.usda")
    stage.GetRootLayer().subLayerPaths.insert(0, wt_layer.identifier)
    with Usd.EditContext(stage, wt_layer):
        if rest_local_pts is not None:
            pts_attr = UsdGeom.Mesh(clothing).CreatePointsAttr()
            pts_attr.Clear()
            pts_attr.Set(Vt.Vec3fArray.FromNumpy(rest_local_pts))
        if rest_local_normals is not None:
            n_attr = UsdGeom.Mesh(clothing).CreateNormalsAttr()
            n_attr.Clear()
            n_attr.Set(Vt.Vec3fArray.FromNumpy(rest_local_normals))
        binding = UsdSkel.BindingAPI.Apply(clothing)
        binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        binding.CreateJointsAttr().Set(joint_order)
        binding.CreateGeomBindTransformAttr().Set(clothing_bind)
        binding.CreateSkinningMethodAttr().Set(skin.GetSkinningMethod())
        clothing.CreateAttribute('sublayer:clothingBind:joints', Sdf.ValueTypeNames.TokenArray, custom=True).Set(transfer_joints)
        clothing.CreateAttribute('sublayer:clothingBind:localTransforms', Sdf.ValueTypeNames.Matrix4dArray, custom=True).Set(transfer_pose)
        joint_indices = binding.CreateJointIndicesPrimvar(False, influence_limit)
        joint_weights = binding.CreateJointWeightsPrimvar(False, influence_limit)
        for primvar, array in ((joint_indices, Vt.IntArray.FromNumpy(result_indices.ravel())),
                               (joint_weights, Vt.FloatArray.FromNumpy(result_weights.ravel()))):
            primvar.BlockIndices()
            primvar.Set(array)
    if wt_cache_key is not None:
        try:
            import prim_item_cache as _pic
            _pic.put_cached_layer("weight_transfer_v2", wt_cache_key, wt_layer, elapsed_s=_time.perf_counter() - t0)
        except Exception:
            pass
    return body, skeleton.GetPrim()


def _stitch_character_skeletons(stage, base_skel_prim, attached_skel_prim, *, align_to_anchor=True, deactivate_attached=True):
    """Merge an attached skeleton (e.g. head rig) into a base skeleton (e.g. body rig).

    Matches shared joints by leaf name (exact first, then unique case-insensitive),
    grafts unique attached joints onto their matching base parent, remaps bound meshes'
    joint indices or per-mesh skel:joints, updates geomBindTransform for world/anchor
    alignment, and merges blend-shape channels if present.
    """
    from pxr import Gf, Usd, UsdGeom, UsdSkel

    if not base_skel_prim or not base_skel_prim.IsValid() or not base_skel_prim.IsA(UsdSkel.Skeleton):
        return [], False
    if not attached_skel_prim or not attached_skel_prim.IsValid() or not attached_skel_prim.IsA(UsdSkel.Skeleton):
        return [], False
    if base_skel_prim.GetPath() == attached_skel_prim.GetPath():
        return [], False

    base_skel = UsdSkel.Skeleton(base_skel_prim)
    att_skel = UsdSkel.Skeleton(attached_skel_prim)

    def _extract_skel_data(skel):
        paths = [str(p) for p in (skel.GetJointsAttr().Get() or [])]
        if not paths:
            return [], [], [], []
        names = [str(n) for n in (skel.GetJointNamesAttr().Get() or [])]
        if len(names) != len(paths):
            names = [p.rsplit('/', 1)[-1] for p in paths]
        rests = list(skel.GetRestTransformsAttr().Get() or [])
        binds = list(skel.GetBindTransformsAttr().Get() or [])
        topo = UsdSkel.Topology(paths)
        if len(binds) != len(paths) and len(rests) == len(paths):
            computed = UsdSkel.ComputeJointSkelTransforms(topo, rests)
            if computed is not None and len(computed) == len(paths):
                binds = list(computed)
        if len(rests) != len(paths) and len(binds) == len(paths):
            computed = UsdSkel.ComputeJointLocalTransforms(topo, binds)
            if computed is not None and len(computed) == len(paths):
                rests = list(computed)
        if len(binds) != len(paths):
            binds = [Gf.Matrix4d(1.0) for _ in paths]
        if len(rests) != len(paths):
            rests = [Gf.Matrix4d(1.0) for _ in paths]
        return paths, names, rests, binds

    base_paths, base_jnames, base_rests, base_binds = _extract_skel_data(base_skel)
    att_paths, att_jnames, att_rests, att_binds = _extract_skel_data(att_skel)
    if not base_paths or not att_paths:
        return [], False

    base_name_to_idx = {name: i for i, name in enumerate(base_jnames)}
    lower_counts = {}
    base_lower_to_idx = {}
    for i, name in enumerate(base_jnames):
        low = name.lower()
        lower_counts[low] = lower_counts.get(low, 0) + 1
        base_lower_to_idx[low] = i

    att_to_base = {}
    for ai, name in enumerate(att_jnames):
        if name in base_name_to_idx:
            att_to_base[ai] = base_name_to_idx[name]
        else:
            low = name.lower()
            if lower_counts.get(low) == 1:
                att_to_base[ai] = base_lower_to_idx[low]

    anchor_a = next((i for i in range(len(att_jnames)) if i in att_to_base), None)
    if anchor_a is None:
        raise ValueError(
            f"Cannot merge skeletons: no shared joint names between "
            f"'{base_skel_prim.GetPath()}' and '{attached_skel_prim.GetPath()}'"
        )

    xform_cache = UsdGeom.XformCache()
    w_base = xform_cache.GetLocalToWorldTransform(base_skel_prim)
    w_att = xform_cache.GetLocalToWorldTransform(attached_skel_prim)
    w_rel = w_att * w_base.GetInverse()
    row_lens = [
        Gf.Vec3d(w_rel[0][0], w_rel[0][1], w_rel[0][2]).GetLength(),
        Gf.Vec3d(w_rel[1][0], w_rel[1][1], w_rel[1][2]).GetLength(),
        Gf.Vec3d(w_rel[2][0], w_rel[2][1], w_rel[2][2]).GetLength(),
    ]
    s_rel = (sum(row_lens) / 3.0) if all(v > 1e-12 for v in row_lens) else 1.0

    def _scale_mat_t(m, s):
        out = Gf.Matrix4d(m)
        t = out.ExtractTranslation()
        out.SetTranslateOnly(Gf.Vec3d(t[0] * s, t[1] * s, t[2] * s))
        return out

    if abs(s_rel - 1.0) > 1e-9:
        att_binds_scaled = [_scale_mat_t(m, s_rel) for m in att_binds]
    else:
        att_binds_scaled = list(att_binds)

    if align_to_anchor:
        anchor_b = att_to_base[anchor_a]
        rigid_to_base = att_binds_scaled[anchor_a].GetInverse() * base_binds[anchor_b]
        if abs(s_rel - 1.0) > 1e-9:
            geom_to_base = Gf.Matrix4d().SetScale(Gf.Vec3d(s_rel, s_rel, s_rel)) * rigid_to_base
        else:
            geom_to_base = rigid_to_base
    else:
        if abs(s_rel - 1.0) > 1e-9:
            rigid_to_base = Gf.Matrix4d().SetScale(Gf.Vec3d(1.0 / s_rel, 1.0 / s_rel, 1.0 / s_rel)) * w_rel
        else:
            rigid_to_base = w_rel
        geom_to_base = w_rel

    uni_paths = list(base_paths)
    uni_jnames = list(base_jnames)
    uni_rests = list(base_rests)
    uni_binds = list(base_binds)
    uni_path_set = set(uni_paths)
    att_path_to_idx = {p: i for i, p in enumerate(att_paths)}
    att_to_uni = {}

    for ai, apath in enumerate(att_paths):
        aname = att_jnames[ai]
        if ai in att_to_base:
            att_to_uni[ai] = att_to_base[ai]
            continue
        new_bind = att_binds_scaled[ai] * rigid_to_base
        if '/' in apath:
            parent_apath, leaf = apath.rsplit('/', 1)
            if parent_apath in att_path_to_idx and att_path_to_idx[parent_apath] in att_to_uni:
                parent_ui = att_to_uni[att_path_to_idx[parent_apath]]
                new_path = f'{uni_paths[parent_ui]}/{leaf}'
                new_rest = new_bind * uni_binds[parent_ui].GetInverse()
            else:
                new_path = apath
                new_rest = new_bind
        else:
            new_path = apath
            new_rest = new_bind
        if new_path in uni_path_set:
            new_path = f'{new_path}_merged_{ai}'
        ui = len(uni_paths)
        uni_paths.append(new_path)
        uni_jnames.append(aname)
        uni_rests.append(new_rest)
        uni_binds.append(new_bind)
        uni_path_set.add(new_path)
        att_to_uni[ai] = ui

    base_skel.CreateJointsAttr().Set(uni_paths)
    base_skel.CreateJointNamesAttr().Set(uni_jnames)
    base_skel.CreateRestTransformsAttr().Set(uni_rests)
    base_skel.CreateBindTransformsAttr().Set(uni_binds)

    att_head_dna = (
        attached_skel_prim.GetCustomDataByKey('sublayer:headDnaSource')
        or attached_skel_prim.GetCustomDataByKey('sublayer:dnaSource')
    )
    if att_head_dna and not base_skel_prim.GetCustomDataByKey('sublayer:headDnaSource'):
        base_skel_prim.SetCustomDataByKey('sublayer:headDnaSource', str(att_head_dna))

    # Merge blend-shape channels if the attached skeleton has a bound animation with blendShapes.
    base_binding = UsdSkel.BindingAPI(base_skel_prim)
    att_binding = UsdSkel.BindingAPI(attached_skel_prim)
    base_anim_targets = list(base_binding.GetAnimationSourceRel().GetTargets()) if base_binding else []
    att_anim_targets = list(att_binding.GetAnimationSourceRel().GetTargets()) if att_binding else []
    if att_anim_targets:
        att_anim_prim = stage.GetPrimAtPath(att_anim_targets[0])
        att_bs = list(UsdSkel.Animation(att_anim_prim).GetBlendShapesAttr().Get() or []) if (
            att_anim_prim and att_anim_prim.IsValid() and att_anim_prim.IsA(UsdSkel.Animation)
        ) else []
        if att_bs:
            if base_anim_targets:
                base_anim_prim = stage.GetPrimAtPath(base_anim_targets[0])
                if base_anim_prim and base_anim_prim.IsValid() and base_anim_prim.IsA(UsdSkel.Animation):
                    base_anim = UsdSkel.Animation(base_anim_prim)
                    base_bs = list(base_anim.GetBlendShapesAttr().Get() or [])
                    seen_bs = set(base_bs)
                    added = [ch for ch in att_bs if ch not in seen_bs]
                    if added:
                        merged_bs = base_bs + added
                        base_anim.CreateBlendShapesAttr().Set(merged_bs)
                        weights_attr = base_anim.GetBlendShapeWeightsAttr()
                        time_samples = weights_attr.GetTimeSamples() if weights_attr else []
                        if time_samples:
                            for tc in time_samples:
                                cur = list(weights_attr.Get(tc) or [])
                                if len(cur) < len(merged_bs):
                                    weights_attr.Set(cur + [0.0] * (len(merged_bs) - len(cur)), tc)
                        else:
                            cur = list(weights_attr.Get() or []) if weights_attr else []
                            if len(cur) < len(merged_bs):
                                base_anim.CreateBlendShapeWeightsAttr().Set(
                                    cur + [0.0] * (len(merged_bs) - len(cur))
                                )

    att_name_to_idx = {name: i for i, name in enumerate(att_jnames)}
    rebound_meshes = []
    att_skel_path = attached_skel_prim.GetPath()
    base_skel_path = base_skel_prim.GetPath()

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        binding = UsdSkel.BindingAPI(prim)
        bound = binding.GetInheritedSkeleton()
        if not bound or bound.GetPath() != att_skel_path:
            continue
        binding = UsdSkel.BindingAPI.Apply(prim)
        mesh_joints = None
        cur = prim
        while cur and cur.IsValid() and not cur.IsPseudoRoot():
            jb = UsdSkel.BindingAPI(cur)
            ja = jb.GetJointsAttr() if jb else None
            if ja and ja.HasAuthoredValue():
                mesh_joints = ja.Get()
                break
            if cur.IsA(UsdSkel.Root):
                break
            cur = cur.GetParent()
        if mesh_joints:
            remapped_joints = []
            for jp in mesh_joints:
                jp_str = str(jp)
                ai = att_path_to_idx.get(jp_str)
                if ai is None:
                    ai = att_name_to_idx.get(jp_str.rsplit('/', 1)[-1])
                if ai is not None and ai in att_to_uni:
                    remapped_joints.append(uni_paths[att_to_uni[ai]])
                else:
                    remapped_joints.append(jp_str)
            binding.CreateJointsAttr().Set(remapped_joints)
        else:
            ji_pv = binding.GetJointIndicesPrimvar()
            if ji_pv and ji_pv.IsDefined():
                ts = ji_pv.GetTimeSamples()
                if ts:
                    for tc in ts:
                        old_vals = list(ji_pv.Get(tc) or [])
                        ji_pv.Set([att_to_uni.get(j, j) for j in old_vals], tc)
                else:
                    old_vals = list(ji_pv.Get() or [])
                    if old_vals:
                        ji_pv.Set([att_to_uni.get(j, j) for j in old_vals])

        old_gbt = binding.GetGeomBindTransformAttr().Get()
        if old_gbt is None:
            old_gbt = Gf.Matrix4d(1.0)
        binding.CreateGeomBindTransformAttr().Set(old_gbt * geom_to_base)
        binding.CreateSkeletonRel().SetTargets([base_skel_path])
        rebound_meshes.append(prim)

    if deactivate_attached:
        base_anim_set = {str(t) for t in base_anim_targets}
        for anim_t in att_anim_targets:
            if str(anim_t) not in base_anim_set:
                ap = stage.GetPrimAtPath(anim_t)
                if ap and ap.IsValid():
                    ap.SetActive(False)
        attached_skel_prim.SetActive(False)

    return rebound_meshes, True


def _character_cfg_has_active_rules(cfg):
    if not isinstance(cfg, dict):
        return False
    if any(r.get('enabled', True) and str(r.get('attachedSkeletonPath') or '').strip() for r in (cfg.get('skeletonMerges') or [])):
        return True
    if any(r.get('enabled', True) and str(r.get('animationPath') or '').strip() for r in (cfg.get('animationOverrides') or [])):
        return True
    if any(r.get('enabled', True) and str(r.get('targetQuery') or '').strip() for r in (cfg.get('skeletonBindings') or [])):
        return True
    if any(str(r.get('meshPattern') or r.get('primPath') or '').strip() for r in (cfg.get('skinnedClothing') or [])):
        return True
    if any(r.get('enabled', True) and str(r.get('targetQuery') or '').strip() and str(r.get('jointName') or '').strip() for r in (cfg.get('jointAttachments') or [])):
        return True
    if any(r.get('enabled', True) and str(r.get('dependencyId') or '').strip() for r in (cfg.get('clothCaches') or [])):
        return True
    if any(
        r.get('enabled', True)
        and (
            (str(r.get('sourceMode') or 'file') == 'file' and str(r.get('dependencyId') or '').strip())
            or (str(r.get('sourceMode') or 'file') == 'upstream' and str(r.get('targetQuery') or '').strip())
        )
        for r in (cfg.get('headGrooms') or [])
    ):
        return True
    return False


def _character_generated_path(stage, parent, prefix, index):
    path = parent.AppendChild(f'{prefix}_{index}')
    while stage.GetPrimAtPath(path):
        index += 1
        path = parent.AppendChild(f'{prefix}_{index}')
    return path


def _reference_mirrored_attachment(stage, source):
    from pxr import Usd

    source_path = source.GetPath()
    path = _character_generated_path(stage, source_path.GetParentPath(), f'{source.GetName()}_Mirror', 1)
    mirror = stage.OverridePrim(path)
    mirror.GetReferences().AddInternalReference(source_path)
    # A subtree reference remaps internal targets, but drops links outside its root.
    # Preserve external links such as bindings to materials alongside the asset.
    for original in Usd.PrimRange(source):
        for prop in original.GetAuthoredProperties():
            if isinstance(prop, Usd.Relationship):
                targets = prop.GetTargets()
                if any(not target.HasPrefix(source_path) for target in targets):
                    stage.GetRelationshipAtPath(prop.GetPath().ReplacePrefix(source_path, path)).SetTargets([
                        target.ReplacePrefix(source_path, path) for target in targets
                    ])
            elif isinstance(prop, Usd.Attribute):
                connections = prop.GetConnections()
                if any(not target.HasPrefix(source_path) for target in connections):
                    stage.GetAttributeAtPath(prop.GetPath().ReplacePrefix(source_path, path)).SetConnections([
                        target.ReplacePrefix(source_path, path) for target in connections
                    ])
    return mirror


def _author_rigid_attachment(prim, skeleton, joint, joint_space, *, node_id=None, rule_id=None, mirror_basis=None):
    from pxr import Gf, Sdf, UsdGeom

    prefix = 'sublayer:rigidAttachment'
    prim.CreateRelationship(prefix + ':skeleton').SetTargets([skeleton.GetPath()])
    prim.CreateAttribute(prefix + ':joint', Sdf.ValueTypeNames.Token).Set(joint)
    anchor = prim.CreateAttribute(prefix + ':jointSpace', Sdf.ValueTypeNames.Matrix4d)
    anchor.Set(joint_space)
    if node_id:
        prim.CreateAttribute(prefix + ':nodeId', Sdf.ValueTypeNames.String).Set(str(node_id))
    if rule_id:
        prim.CreateAttribute(prefix + ':ruleId', Sdf.ValueTypeNames.String).Set(str(rule_id))
    if mirror_basis is not None:
        prim.CreateAttribute(prefix + ':mirrorBasis', Sdf.ValueTypeNames.Matrix4d).Set(Gf.Matrix4d(mirror_basis))
    xf = UsdGeom.Xformable(prim)
    preserved_scale_ops = [
        op
        for op in xf.GetOrderedXformOps()
        if op.GetOpType() == UsdGeom.XformOp.TypeScale and 'rigidAttachment' not in op.GetOpName()
    ]
    xf.ClearXformOpOrder()
    mat_op = xf.AddTransformOp(opSuffix='rigidAttachment')
    if preserved_scale_ops:
        xf.SetXformOpOrder([mat_op] + preserved_scale_ops)
    return mat_op, anchor


def _is_character_exploded_preview(prim):
    return any(part == '_ExplodedPreview' for part in str(prim.GetPath()).split('/'))


def update_rigid_character_attachments(stage, attachments=None, live_grooms=None):
    """Recompose rigid prop and groom xforms against the current skeletal pose."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel

    prefixes = ('sublayer:rigidAttachment', 'sublayer:headGroom')
    if attachments is None:
        attachments = [
            prim for prim in stage.Traverse()
            if any(prim.HasRelationship(prefix + ':skeleton') for prefix in prefixes)
        ]
    if not attachments and not live_grooms:
        return []
    cache = UsdSkel.Cache()
    for prim in stage.Traverse():
        if prim.IsA(UsdSkel.Root):
            cache.Populate(UsdSkel.Root(prim), Usd.TraverseInstanceProxies())

    xforms = UsdGeom.XformCache()
    updates = []
    refreshed_rules = {}
    for prim in attachments:
        if _is_character_exploded_preview(prim):
            continue
        prefix = next((p for p in prefixes if prim.HasRelationship(p + ':skeleton')), None)
        if prefix is None:
            continue
        targets = prim.GetRelationship(prefix + ':skeleton').GetTargets()
        skeleton = stage.GetPrimAtPath(targets[0]) if targets else None
        if not skeleton or not skeleton.IsA(UsdSkel.Skeleton):
            continue
        query = cache.GetSkelQuery(UsdSkel.Skeleton(skeleton))
        joint = prim.GetAttribute(prefix + ':joint').Get()
        if not query or not joint:
            continue
        joint_index = _find_joint_index(query.GetJointOrder(), joint)
        anchor_attr = prim.GetAttribute(prefix + ':jointSpace')
        anchor = anchor_attr.Get() if anchor_attr else None
        op_name = 'xformOp:transform:rigidAttachment' if prefix == prefixes[0] else 'xformOp:transform'
        transform = next((op for op in UsdGeom.Xformable(prim).GetOrderedXformOps() if op.GetOpName() == op_name), None)
        if joint_index is None or anchor is None or not transform:
            continue
        parent = prim.GetParent()
        animation = query.GetAnimQuery()
        samples = set(animation.GetJointTransformTimeSamples()) if animation else set()
        samples.update(transform.GetTimeSamples())
        for ancestor in (skeleton, parent):
            while ancestor and not ancestor.IsPseudoRoot():
                xf = UsdGeom.Xformable(ancestor)
                if xf:
                    samples.update(xf.GetTimeSamples())
                    if xf.GetResetXformStack():
                        break
                ancestor = ancestor.GetParent()
        start, end = stage.GetStartTimeCode(), stage.GetEndTimeCode()
        if len(samples) > 1 and 0 < end - start <= 1000:
            samples.update(float(frame) for frame in range(int(round(start)), int(round(end)) + 1))

        mirror_attr = prim.GetAttribute(prefix + ':mirrorBasis') if prefix == prefixes[0] else None
        mirror_basis = Gf.Matrix4d(mirror_attr.Get()) if (mirror_attr and mirror_attr.HasAuthoredValue()) else Gf.Matrix4d(1.0)
        offset_only = anchor * mirror_basis.GetInverse()

        transform.GetAttr().Clear()
        timecode_list = [Usd.TimeCode.Default(), *map(Usd.TimeCode, sorted(samples))]
        sample_records = []
        joint_world_samples = []
        for timecode in timecode_list:
            joints = query.ComputeJointSkelTransforms(timecode)
            if joints is None or joint_index >= len(joints):
                continue
            xforms.SetTime(timecode)
            skel_world = xforms.GetLocalToWorldTransform(skeleton)
            raw_joint_world = joints[joint_index] * skel_world
            joint_world_with_mirror = mirror_basis * raw_joint_world
            parent_world = (
                xforms.GetLocalToWorldTransform(parent)
                if parent and parent.GetPath() != Sdf.Path.absoluteRootPath
                else Gf.Matrix4d(1.0)
            )
            post_mat = joint_world_with_mirror * parent_world.GetInverse()
            transform.Set(offset_only * post_mat, timecode)
            if live_grooms is not None and prefix == prefixes[0]:
                sample_records.append((timecode, post_mat))
                if not timecode.IsDefault() or not samples:
                    joint_world_samples.append((timecode, Gf.Matrix4d(raw_joint_world)))
        if live_grooms is not None and prefix == prefixes[0]:
            nid_attr = prim.GetAttribute(prefix + ':nodeId')
            rid_attr = prim.GetAttribute(prefix + ':ruleId')
            nid = nid_attr.Get() if (nid_attr and nid_attr.HasAuthoredValue()) else None
            rid = rid_attr.Get() if (rid_attr and rid_attr.HasAuthoredValue()) else None
            if nid and rid:
                key = ('joint', nid, rid)
                bucket = refreshed_rules.setdefault(key, {'prim_entries': [], 'joint_world_samples': None})
                if bucket['joint_world_samples'] is None and joint_world_samples:
                    bucket['joint_world_samples'] = joint_world_samples
                bucket['prim_entries'].append({
                    'prim_path': str(prim.GetPath()),
                    'mat_op': transform,
                    'joint_space_attr': anchor_attr,
                    'mirror_basis': mirror_basis,
                    'samples': sample_records,
                })
        updates.append(prim)

    if live_grooms is not None:
        for key, bucket in refreshed_rules.items():
            prev_entry = live_grooms.get(key) or {}
            live_grooms[key] = {
                **prev_entry,
                'kind': 'joint',
                'prim_entries': bucket['prim_entries'],
                'joint_world_samples': bucket['joint_world_samples'] or prev_entry.get('joint_world_samples') or [],
            }
        # Also refresh joint_world_samples for joint rules whose targetQuery matched 0 prims
        for key, entry in list(live_grooms.items()):
            if (
                isinstance(key, tuple)
                and len(key) == 3
                and key[0] == 'joint'
                and key not in refreshed_rules
                and isinstance(entry, dict)
                and entry.get('skeleton_path')
                and entry.get('joint_name')
            ):
                sk = stage.GetPrimAtPath(entry['skeleton_path'])
                if sk and sk.IsValid() and sk.IsA(UsdSkel.Skeleton):
                    sq = cache.GetSkelQuery(UsdSkel.Skeleton(sk))
                    ji = _find_joint_index(sq.GetJointOrder(), entry['joint_name']) if sq else None
                    if sq and ji is not None:
                        anim = sq.GetAnimQuery()
                        ts = sorted(set(float(t) for t in anim.GetJointTransformTimeSamples())) if anim else []
                        tcs = [Usd.TimeCode(t) for t in ts] if ts else [Usd.TimeCode.Default()]
                        jws = []
                        for tc in tcs:
                            joints = sq.ComputeJointSkelTransforms(tc)
                            if joints is not None and ji < len(joints):
                                xforms.SetTime(tc)
                                jws.append((tc, Gf.Matrix4d(joints[ji] * xforms.GetLocalToWorldTransform(sk))))
                        if jws:
                            entry['joint_world_samples'] = jws
    return updates


def compose_character_node(inputs, node, files=None, reload=False, wrap_fn=None, live_grooms=None, frame=None):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel

    cfg = node.get('character') or {}
    has_rules = _character_cfg_has_active_rules(cfg)
    single_sublayer = len(inputs) == 1
    inspect_inputs = bool(node.get('_inspectCharacterInputs'))
    inherited_branches = set()
    inherited_roots = []
    assembly_key = 'sublayer:characterAssembly'
    base_skeleton_rel = 'sublayer:character:baseSkeleton'

    if single_sublayer:
        upstream = inputs[0][1]
        overlay = Sdf.Layer.CreateAnonymous('character.usda')
        overlay.subLayerPaths = [upstream.GetRootLayer().identifier]
        stage = Usd.Stage.Open(overlay)
        inherit_stage_metrics(stage, upstream)
        default_prim = stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath())
        stage.SetDefaultPrim(default_prim)
        root = default_prim
        keepalive = [upstream, overlay, stage]
        inherited_roots.append(root)
        if not has_rules and not cfg.get('baseSkeletonPath'):
            if not inspect_inputs:
                root.SetCustomDataByKey(assembly_key, True)
            # No active character rules: preserve upstream prim paths, SkelRoots, and
            # instancing identically so adding a Character node is a 0 ms stage-diff no-op.
            return stage, keepalive
    else:
        stage = Usd.Stage.CreateInMemory()
        root = UsdSkel.Root.Define(stage, '/Scene').GetPrim()
        stage.SetDefaultPrim(root)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetStartTimeCode(min(s.GetStartTimeCode() for _, s in inputs))
        stage.SetEndTimeCode(max(s.GetEndTimeCode() for _, s in inputs))
        keepalive = [stage]

        for edge_id, upstream in inputs:
            name = 'Branch_' + hashlib.sha256(edge_id.encode()).hexdigest()[:16]
            prim = stage.OverridePrim('/Scene/' + name)
            prim.GetReferences().AddReference(
                upstream.GetRootLayer().identifier,
                upstream.GetDefaultPrim().GetPath(),
            )
            mark_reference_instanceable(prim, upstream, enable=False)
            if not inspect_inputs:
                for assembled in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                    if assembled.GetCustomDataByKey(assembly_key):
                        inherited_branches.add(str(prim.GetPath()))
                        inherited_roots.append(assembled)
                        break
            keepalive.append(upstream)

    if inspect_inputs:
        return stage, keepalive
    root.SetCustomDataByKey(assembly_key, True)

    # Consolidate everything under one UsdSkel.Root at /Scene so UsdSkel.Cache
    # and Hydra skinning evaluate bound clothing and accessories uniformly.
    # Also clear instanceable on branch/source wrappers so accessories and clothing
    # can be edited (transforms, skeleton bindings, deactivation) without proxy errors.
    root.SetTypeName('SkelRoot')
    while True:
        instances = [p for p in stage.Traverse() if p.IsInstance()]
        if not instances:
            break
        for inst in instances:
            inst.SetInstanceable(False)
    for prim in list(stage.Traverse()):
        if prim.GetPath() != root.GetPath() and prim.GetTypeName() == 'SkelRoot':
            prim.SetTypeName('Xform')

    base_skel_path = str(cfg.get('baseSkeletonPath') or '').strip()
    if not base_skel_path:
        if single_sublayer and not root.HasRelationship(base_skeleton_rel):
            inherited_roots.extend(p for p in stage.Traverse() if p.HasRelationship(base_skeleton_rel))
        for inherited_root in inherited_roots:
            relation = inherited_root.GetRelationship(base_skeleton_rel)
            inherited = relation.GetTargets() if relation else []
            if inherited:
                base_skel_path = str(inherited[0])
                break
    referenced_prims = []
    deformed_surfaces = False
    skel_pose_changed = False

    def _resolve_skeleton(path_str):
        cand = str(path_str or '').strip() or base_skel_path
        if cand:
            p = stage.GetPrimAtPath(cand)
            if p and p.IsValid() and p.IsA(UsdSkel.Skeleton):
                return p
            for sk in stage.Traverse():
                if sk.IsA(UsdSkel.Skeleton) and str(sk.GetPath()).endswith(cand):
                    return sk
        for sk in stage.Traverse():
            if sk.IsA(UsdSkel.Skeleton):
                return sk
        return None

    # -1. Skeleton merges (stitch secondary/head skeletons into a base skeleton before animations/bindings/attachments)
    include_all_inputs = bool(node.get('_includeAllCharacterInputs'))
    for rule in cfg.get('skeletonMerges') or []:
        if not rule.get('enabled', True):
            continue
        attached_path_str = str(rule.get('attachedSkeletonPath') or '').strip()
        if not attached_path_str:
            continue
        base_target = _resolve_skeleton(rule.get('baseSkeletonPath'))
        attached_target = stage.GetPrimAtPath(attached_path_str)
        if not attached_target or not attached_target.IsValid() or not attached_target.IsA(UsdSkel.Skeleton):
            attached_target = None
            for sk in stage.Traverse():
                if sk.IsA(UsdSkel.Skeleton) and str(sk.GetPath()).endswith(attached_path_str):
                    attached_target = sk
                    break
        if not base_target or not attached_target or base_target.GetPath() == attached_target.GetPath():
            continue
        rebound_meshes, merged = _stitch_character_skeletons(
            stage,
            base_target,
            attached_target,
            align_to_anchor=bool(rule.get('alignToAnchor', True)),
            deactivate_attached=not include_all_inputs,
        )
        if merged:
            referenced_prims.append(base_target)
            referenced_prims.extend(rebound_meshes)
            deformed_surfaces = True
            skel_pose_changed = True

    # 0. Animation / Pose overrides (applied before skeleton bindings and joint attachments)
    anim_overrides = [
        r for r in (cfg.get('animationOverrides') or [])
        if r.get('enabled', True) and str(r.get('animationPath') or '').strip()
    ]
    if anim_overrides:
        for idx, rule in enumerate(anim_overrides):
            target_skel = _resolve_skeleton(rule.get('skeletonPath'))
            if not target_skel:
                continue
            anim_path_str = str(rule.get('animationPath') or '').strip()
            anim_prim = stage.GetPrimAtPath(anim_path_str)
            if not anim_prim or not anim_prim.IsValid() or not anim_prim.IsA(UsdSkel.Animation):
                for p in stage.Traverse():
                    if p.IsA(UsdSkel.Animation) and str(p.GetPath()).endswith(anim_path_str):
                        anim_prim = p
                        break
            if not anim_prim or not anim_prim.IsValid() or not anim_prim.IsA(UsdSkel.Animation):
                continue
            # Ensure the animation prim is active in case an earlier rule or source deactivated it
            if not anim_prim.IsActive():
                anim_prim.SetActive(True)
            mode = str(rule.get('mode') or 'pose')
            skel_binding = UsdSkel.BindingAPI.Apply(target_skel)
            bound_anim_prim, created_new = align_animation_to_skeleton(
                stage,
                anim_prim,
                target_skel,
                _character_generated_path(stage, root.GetPath(), '_OrchFlowCharAnim', idx),
                mode=mode,
                pose_time=float(rule.get('poseTime', 0.0)),
            )
            skel_binding.CreateAnimationSourceRel().SetTargets([bound_anim_prim.GetPath()])
            deformed_surfaces = True
            skel_pose_changed = True
            if not created_new:
                referenced_prims.append(anim_prim)

    # 1. Skeleton bindings (assign wildcard entries to skeletons)
    for rule in cfg.get('skeletonBindings') or []:
        if not rule.get('enabled', True):
            continue
        query = str(rule.get('targetQuery') or '').strip()
        if not query:
            continue
        target_skel = _resolve_skeleton(rule.get('skeletonPath'))
        if not target_skel:
            continue
        deactivate_src = bool(rule.get('deactivateSourceSkeletons', True))
        target_binding = UsdSkel.BindingAPI(target_skel)
        target_anims = set(
            str(t) for t in (target_binding.GetAnimationSourceRel().GetTargets() if target_binding else [])
        )
        matched = [
            p for p in stage.Traverse()
            if str(p.GetPath()) != '/Scene'
            and not p.IsA(UsdSkel.Skeleton)
            and not p.IsA(UsdSkel.Animation)
            and _character_query_matches(query, str(p.GetPath()))
        ]
        for m_prim in _filter_outermost_prims(matched):
            referenced_prims.append(m_prim)
            for sub in Usd.PrimRange(m_prim):
                if deactivate_src and (sub.IsA(UsdSkel.Skeleton) or sub.IsA(UsdSkel.Animation)):
                    if sub.GetPath() != target_skel.GetPath() and str(sub.GetPath()) not in target_anims:
                        sub.SetActive(False)
                elif (
                    sub.IsA(UsdGeom.Mesh)
                    or sub.HasAPI(UsdSkel.BindingAPI)
                    or sub.GetAttribute('primvars:skel:jointIndices').HasAuthoredValue()
                ):
                    binding = UsdSkel.BindingAPI.Apply(sub)
                    binding.CreateSkeletonRel().SetTargets([target_skel.GetPath()])
                    deformed_surfaces = True

    body_path = cfg.get('clothingBodyPath') or ''
    clothing_meshes = {}
    transfers = {}
    mesh_candidates = None
    for row in cfg.get('skinnedClothing') or []:
        pattern = str(row.get('meshPattern') or '').strip()
        path = row.get('primPath')
        if pattern:
            import re

            try:
                match = _compile_prim_path_query(pattern)
            except re.error as error:
                raise ValueError(f"Invalid clothing mesh pattern {pattern!r}: {error}") from error
            if mesh_candidates is None:
                mesh_candidates = {
                    str(prim.GetPath()): prim for prim in stage.Traverse()
                    if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()) != body_path
                }
            full_path = '/' in pattern
            matches = [prim for path, prim in mesh_candidates.items() if match(path if full_path else prim.GetName())]
            if not matches and row.get('transferWeights'):
                raise ValueError(f"Clothing mesh pattern matched no meshes: {pattern}")
        elif path:
            clothing = stage.GetPrimAtPath(path)
            if not clothing or not clothing.IsA(UsdGeom.Mesh):
                if row.get('transferWeights'):
                    raise ValueError(f"Skinned clothing transfer requires a mesh prim: {path}")
                continue
            matches = [clothing]
        else:
            continue
        for clothing in matches:
            mesh_path = str(clothing.GetPath())
            clothing_meshes[mesh_path] = clothing
            if row.get('transferWeights'):
                transfer_frame = row.get('transferFrame')
                if transfer_frame is None:
                    transfer_frame = frame
                transfer = (transfer_frame, str(row.get('transferMode') or 'surface'))
                if mesh_path in transfers and transfers[mesh_path] != transfer:
                    raise ValueError(f"Clothing mesh {mesh_path} has conflicting weight transfers")
                transfers[mesh_path] = transfer

    referenced_prims.extend(clothing_meshes.values())
    deformed_surfaces = deformed_surfaces or bool(clothing_meshes)
    for mesh_path, (transfer_frame, transfer_mode) in transfers.items():
        referenced_prims.extend(_transfer_character_clothing_weights(
            stage, root, body_path, clothing_meshes[mesh_path],
            transfer_frame=transfer_frame, transfer_mode=transfer_mode,
        ))

    # 2. Joint attachments (assign wildcard prims/Xforms to follow joints via UsdSkel.Cache)
    joint_rules = [
        r for r in (cfg.get('jointAttachments') or [])
        if r.get('enabled', True) and str(r.get('jointName') or '').strip()
    ]
    if joint_rules:
        skel_cache = UsdSkel.Cache()
        skel_cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
        xform_cache = UsdGeom.XformCache()
        start_tc = stage.GetStartTimeCode()
        end_tc = stage.GetEndTimeCode()
        attachment_prims = list(stage.Traverse())

        def _prim_display_path(p):
            parts = []
            cur = p
            while cur and cur.IsValid() and not cur.IsPseudoRoot():
                name = cur.GetName()
                if name.startswith('Branch_'):
                    dn = cur.GetDisplayName()
                    if dn:
                        name = dn
                parts.append(name)
                cur = cur.GetParent()
            return '/' + '/'.join(reversed(parts))

        for rule in joint_rules:
            target_skel = _resolve_skeleton(rule.get('skeletonPath'))
            if not target_skel:
                continue
            skel_query = skel_cache.GetSkelQuery(UsdSkel.Skeleton(target_skel))
            if not skel_query:
                continue
            joint_order = skel_query.GetJointOrder()
            joint_idx = _find_joint_index(joint_order, rule.get('jointName'))
            if joint_idx is None:
                continue

            anim_query = skel_query.GetAnimQuery()
            anim_samples = anim_query.GetJointTransformTimeSamples() if anim_query else []
            if len(anim_samples) > 1:
                if end_tc > start_tc and (end_tc - start_tc) <= 1000:
                    frames = [float(f) for f in range(int(round(start_tc)), int(round(end_tc)) + 1)]
                    timecodes = sorted(set(float(t) for t in anim_samples) | set(frames))
                else:
                    timecodes = sorted(float(t) for t in anim_samples)
            elif end_tc > start_tc and (end_tc - start_tc) <= 1000 and anim_query and anim_query.JointTransformsMightBeTimeVarying():
                timecodes = [float(f) for f in range(int(round(start_tc)), int(round(end_tc)) + 1)]
            else:
                timecodes = [Usd.TimeCode.Default()]

            joint_world_samples = []
            if live_grooms is not None:
                for tc in timecodes:
                    xform_cache.SetTime(tc)
                    joint_skel_xforms = skel_query.ComputeJointSkelTransforms(tc)
                    if joint_skel_xforms and joint_idx < len(joint_skel_xforms):
                        skel_world = xform_cache.GetLocalToWorldTransform(target_skel)
                        joint_world_samples.append((tc, Gf.Matrix4d(joint_skel_xforms[joint_idx] * skel_world)))

            query = str(rule.get('targetQuery') or '').strip()
            matched = [
                p for p in attachment_prims
                if query
                and str(p.GetPath()) != '/Scene'
                and not _is_character_exploded_preview(p)
                and p.IsA(UsdGeom.Xformable)
                and not p.IsA(UsdSkel.Skeleton)
                and not p.IsA(UsdSkel.Animation)
                and not target_skel.GetPath().HasPrefix(p.GetPath())
                and (
                    _character_query_matches(query, str(p.GetPath()))
                    or _character_query_matches(query, _prim_display_path(p))
                )
            ]
            outermost = _filter_outermost_prims(matched)
            if not outermost:
                if live_grooms is not None and joint_world_samples:
                    live_grooms[('joint', node.get('id'), rule.get('id'))] = {
                        'kind': 'joint',
                        'prim_entries': [],
                        'joint_world_samples': joint_world_samples,
                        'skeleton_path': str(target_skel.GetPath()),
                        'joint_name': joint_order[joint_idx],
                    }
                continue
            attachments = [(prim, joint_idx, Gf.Matrix4d(1)) for prim in outermost]
            if rule.get('mirror'):
                opposite = _find_opposite_joint_index(joint_order, joint_idx)
                if opposite is None:
                    # Central joint (e.g. head, neck, spine, pelvis): mirror across the
                    # skeleton's lateral symmetry plane on the same joint.
                    opposite = joint_idx
                mirror_basis = _mirrored_joint_basis(skel_query, joint_idx, opposite)
                attachments.extend(
                    (_reference_mirrored_attachment(stage, prim), opposite, mirror_basis) for prim in outermost
                )
            referenced_prims.extend(prim for prim, _, _ in attachments)
            referenced_prims.append(target_skel)

            offset_mat = _joint_attachment_offset(rule)
            live_prim_entries = []

            for attachment_index, (prim, attachment_joint, mirror_basis) in enumerate(attachments):
                if prim.HasAPI(UsdSkel.BindingAPI):
                    rel = prim.GetRelationship('skel:skeleton')
                    if rel and rel.HasAuthoredTargets():
                        rel.ClearTargets(True)
                pre_mat = None
                if rule.get('centerOrigin'):
                    try:
                        local_bbox_cache = UsdGeom.BBoxCache(
                            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False
                        )
                        local_rng = local_bbox_cache.ComputeLocalBound(prim).ComputeAlignedRange()
                        if not local_rng.IsEmpty():
                            lc = (local_rng.GetMin() + local_rng.GetMax()) * 0.5
                            pre_mat = Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(-float(lc[0]), -float(lc[1]), -float(lc[2])))
                    except Exception:
                        pre_mat = None
                eff_offset = (pre_mat * offset_mat) if pre_mat is not None else offset_mat
                mat_op, joint_space_attr = _author_rigid_attachment(
                    prim,
                    target_skel,
                    joint_order[attachment_joint],
                    eff_offset * mirror_basis,
                    node_id=node.get('id'),
                    rule_id=rule.get('id'),
                    mirror_basis=mirror_basis,
                )
                sample_records = []
                for tc in timecodes:
                    xform_cache.SetTime(tc)
                    joint_skel_xforms = skel_query.ComputeJointSkelTransforms(tc)
                    if not joint_skel_xforms or attachment_joint >= len(joint_skel_xforms):
                        continue
                    skel_world = xform_cache.GetLocalToWorldTransform(target_skel)
                    joint_world = mirror_basis * joint_skel_xforms[attachment_joint] * skel_world
                    parent = prim.GetParent()
                    parent_world = (
                        xform_cache.GetLocalToWorldTransform(parent)
                        if parent and parent.GetPath() != Sdf.Path.absoluteRootPath
                        else Gf.Matrix4d(1.0)
                    )
                    post_mat = joint_world * parent_world.GetInverse()
                    local_mat = eff_offset * post_mat
                    mat_op.Set(local_mat, tc)
                    sample_records.append((tc, post_mat))
                if live_grooms is not None:
                    live_prim_entries.append({
                        'prim_path': str(prim.GetPath()),
                        'mat_op': mat_op,
                        'joint_space_attr': joint_space_attr,
                        'mirror_basis': mirror_basis,
                        'pre_mat': pre_mat,
                        'samples': sample_records,
                    })
            if live_grooms is not None:
                live_grooms[('joint', node.get('id'), rule.get('id'))] = {
                    'kind': 'joint',
                    'prim_entries': live_prim_entries,
                    'joint_world_samples': joint_world_samples,
                    'skeleton_path': str(target_skel.GetPath()),
                    'joint_name': joint_order[joint_idx],
                }

        if cfg.get('explodedPreview'):
            preview_root_path = Sdf.Path('/Scene/_ExplodedPreview')
            preview_root = stage.DefinePrim(preview_root_path, 'Xform')
            left_idx = 0
            right_idx = 0
            for rule_index, rule in enumerate(joint_rules):
                target_skel = _resolve_skeleton(rule.get('skeletonPath'))
                if not target_skel:
                    continue
                skel_query = skel_cache.GetSkelQuery(UsdSkel.Skeleton(target_skel))
                if not skel_query:
                    continue
                joint_order = skel_query.GetJointOrder()
                joint_idx = _find_joint_index(joint_order, rule.get('jointName'))
                if joint_idx is None:
                    continue
                query = str(rule.get('targetQuery') or '').strip()
                if not query:
                    continue
                matched = [
                    p for p in attachment_prims
                    if str(p.GetPath()) != '/Scene'
                    and not _is_character_exploded_preview(p)
                    and p.IsA(UsdGeom.Xformable)
                    and not p.IsA(UsdSkel.Skeleton)
                    and not p.IsA(UsdSkel.Animation)
                    and not target_skel.GetPath().HasPrefix(p.GetPath())
                    and (
                        _character_query_matches(query, str(p.GetPath()))
                        or _character_query_matches(query, _prim_display_path(p))
                    )
                ]
                outermost = _filter_outermost_prims(matched)
                if not outermost:
                    continue
                joint_name = str(rule.get('jointName') or '')
                jl = joint_name.lower()
                is_char_right = any(tok in jl for tok in ('_r', '.r', '-r', 'right'))
                is_char_left = any(tok in jl for tok in ('_l', '.l', '-l', 'left'))
                if is_char_right and not is_char_left:
                    side = -1
                    slot = left_idx
                    left_idx += 1
                elif is_char_left and not is_char_right:
                    side = 1
                    slot = right_idx
                    right_idx += 1
                elif rule_index % 2 == 0:
                    side = -1
                    slot = left_idx
                    left_idx += 1
                else:
                    side = 1
                    slot = right_idx
                    right_idx += 1

                tc_default = Usd.TimeCode.Default()
                xform_cache.SetTime(tc_default)
                joint_skel_xforms = skel_query.ComputeJointSkelTransforms(tc_default)
                if joint_skel_xforms and joint_idx < len(joint_skel_xforms):
                    skel_world = xform_cache.GetLocalToWorldTransform(target_skel)
                    joint_world = Gf.Matrix4d(joint_skel_xforms[joint_idx] * skel_world)
                    j_pos = joint_world.ExtractTranslation()
                    target_y = float(j_pos[1])
                    joint_rot_scale = Gf.Matrix4d(joint_world)
                    joint_rot_scale.SetTranslateOnly(Gf.Vec3d(0.0, 0.0, 0.0))
                else:
                    target_y = 1.2 + slot * 0.45
                    joint_rot_scale = Gf.Matrix4d(1.0)

                explode_axis = str(cfg.get('explodedAxis') or 'X').upper()
                if explode_axis == 'Z':
                    explode_x = 0.0
                    explode_z = float(side * 0.95)
                else:
                    explode_x = float(side * 0.95)
                    explode_z = 0.0
                explode_y = float(max(0.95, min(1.75, target_y)))
                offset_mat = _joint_attachment_offset({
                    **rule,
                    'offsetTranslation': [0.0, 0.0, 0.0],
                    'offsetPivot': [0.0, 0.0, 0.0],
                }) * joint_rot_scale
                bbox_cache = UsdGeom.BBoxCache(tc_default, [UsdGeom.Tokens.default_], useExtentsHint=False)

                for dup_i, src_prim in enumerate(outermost):
                    # Keep preview paths tied to attachment identity when rules are inserted or removed.
                    preview_id = hashlib.sha256(f"{node.get('id')}:{rule.get('id')}:{src_prim.GetPath()}".encode()).hexdigest()[:16]
                    dup_name = f'{src_prim.GetName()}_{preview_id}'
                    dup_path = _character_generated_path(stage, preview_root_path, dup_name, 1)
                    dup_prim = stage.OverridePrim(dup_path)
                    src_path = src_prim.GetPath()
                    dup_prim.GetReferences().AddInternalReference(src_path)
                    for original in Usd.PrimRange(src_prim):
                        for prop in original.GetAuthoredProperties():
                            if isinstance(prop, Usd.Relationship):
                                if prop.GetName() in ('sublayer:rigidAttachment:skeleton', 'sublayer:headGroom:skeleton'):
                                    rel = stage.GetRelationshipAtPath(prop.GetPath().ReplacePrefix(src_path, dup_path))
                                    if rel:
                                        rel.SetTargets([])
                                    continue
                                targets = prop.GetTargets()
                                if any(not t.HasPrefix(src_path) for t in targets):
                                    rel = stage.GetRelationshipAtPath(prop.GetPath().ReplacePrefix(src_path, dup_path))
                                    if rel:
                                        rel.SetTargets([t.ReplacePrefix(src_path, dup_path) for t in targets])
                    if dup_prim.HasAPI(UsdSkel.BindingAPI):
                        rel = dup_prim.GetRelationship('skel:skeleton')
                        if rel and rel.HasAuthoredTargets():
                            rel.ClearTargets(True)
                    dup_xf = UsdGeom.Xformable(dup_prim)
                    dup_xf.ClearXformOpOrder()
                    mat_op = dup_xf.AddTransformOp(opSuffix='explodedPreview')
                    # Placement is calculated in world space; do not inherit character root transforms.
                    dup_xf.SetResetXformStack(True)
                    mat_op.Set(offset_mat)
                    bbox = bbox_cache.ComputeWorldBound(dup_prim)
                    rng = bbox.ComputeAlignedRange()
                    if not rng.IsEmpty():
                        bcenter = (rng.GetMin() + rng.GetMax()) * 0.5
                        shift_mat = Gf.Matrix4d(1.0).SetTranslate(
                            Gf.Vec3d(
                                explode_x - float(bcenter[0]),
                                explode_y + dup_i * 0.35 - float(bcenter[1]),
                                explode_z - float(bcenter[2]),
                            )
                        )
                        place_mat = offset_mat * shift_mat
                    else:
                        place_mat = offset_mat * Gf.Matrix4d(1.0).SetTranslate(
                            Gf.Vec3d(explode_x, explode_y + dup_i * 0.35, explode_z)
                        )
                    mat_op.Set(place_mat)
                    if live_grooms is not None:
                        lg_entry = live_grooms.get(('joint', node.get('id'), rule.get('id')))
                        if lg_entry is not None:
                            lg_entry.setdefault('exploded_entries', []).append({
                                'prim_path': str(dup_path),
                                'dup_prim': dup_prim,
                                'mat_op': mat_op,
                                'joint_rot_scale': joint_rot_scale,
                                'explode_pos': (explode_x, explode_y + dup_i * 0.35, explode_z),
                            })
                            lg_entry['exploded_pos'] = [explode_x, explode_y + dup_i * 0.35, explode_z]

    # 3. Animated Cloth Caches (attached to character root with scale/up/front overrides)
    cloth_caches = [
        r for r in (cfg.get('clothCaches') or [])
        if r.get('enabled', True) and str(r.get('dependencyId') or '').strip()
    ]
    if cloth_caches and files:
        base_skel = _resolve_skeleton('')
        char_root = base_skel.GetParent() if base_skel and base_skel.GetParent() else root
        if not char_root or char_root.GetPath() == Sdf.Path.absoluteRootPath:
            char_root = root
        for idx, cc in enumerate(cloth_caches):
            dep_id = str(cc.get('dependencyId') or '').strip()
            cache_path = files.get(dep_id)
            if not cache_path:
                continue
            if not os.path.isfile(cache_path):
                raise ValueError(f'Cloth cache file does not exist: {cache_path}')
            src_stage = _open_source_stage(cache_path, reload=reload)
            keepalive.append(src_stage)
            axis = str(cc.get('axis') or 'preserve')
            front_axis = str(cc.get('frontAxis') or 'preserve')
            scale = float(cc.get('scale', 1.0))
            time_offset = float(cc.get('timeOffset', 0.0))
            if wrap_fn is not None:
                norm_path = os.path.normcase(os.path.abspath(cache_path))
                mtime = os.path.getmtime(cache_path)
                wrapped = wrap_fn(
                    src_stage,
                    instanced=False,
                    norm_path=norm_path,
                    mtime=mtime,
                    axis=axis,
                    front_axis=front_axis,
                    node_scale=scale,
                )
            else:
                wrapped = src_stage
            keepalive.append(wrapped)

            attach_parent = char_root if cc.get('attachToRoot', True) else root
            cache_prim_path = _character_generated_path(stage, attach_parent.GetPath(), 'ClothCache', idx)
            cache_prim = stage.OverridePrim(cache_prim_path)
            default_prim = wrapped.GetDefaultPrim()
            target_prim_path = default_prim.GetPath() if default_prim and default_prim.IsValid() else wrapped.GetPseudoRoot().GetChildren()[0].GetPath()
            if abs(time_offset) > 1e-9:
                cache_prim.GetReferences().AddReference(
                    wrapped.GetRootLayer().identifier,
                    target_prim_path,
                    Sdf.LayerOffset(offset=time_offset),
                )
            else:
                cache_prim.GetReferences().AddReference(
                    wrapped.GetRootLayer().identifier,
                    target_prim_path,
                )
            mark_reference_instanceable(cache_prim, wrapped, enable=False)
            deformed_surfaces = True

            c_start = float(wrapped.GetStartTimeCode()) + time_offset
            c_end = float(wrapped.GetEndTimeCode()) + time_offset
            if c_end > c_start:
                if stage.GetEndTimeCode() <= stage.GetStartTimeCode():
                    stage.SetStartTimeCode(c_start)
                    stage.SetEndTimeCode(c_end)
                else:
                    stage.SetStartTimeCode(min(stage.GetStartTimeCode(), c_start))
                    stage.SetEndTimeCode(max(stage.GetEndTimeCode(), c_end))

    # 4. Head Grooms (external .abc/.usd files or connected upstream prims attached to head joint or head mesh surface)
    head_grooms = [
        r for r in (cfg.get('headGrooms') or [])
        if r.get('enabled', True)
        and (
            (str(r.get('sourceMode') or 'file') == 'file' and str(r.get('dependencyId') or '').strip())
            or (str(r.get('sourceMode') or 'file') == 'upstream' and str(r.get('targetQuery') or '').strip())
        )
    ]
    bound_in_this_node = set()
    head_surface_caches = {}
    if head_grooms:
        rigid_grooms = {}
        skel_cache = UsdSkel.Cache()
        skel_cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
        xform_cache = UsdGeom.XformCache()
        start_tc = stage.GetStartTimeCode()
        end_tc = stage.GetEndTimeCode()

        def _timecodes_for_skel_query(sq):
            anim_q = sq.GetAnimQuery() if sq else None
            anim_samples = anim_q.GetJointTransformTimeSamples() if anim_q else []
            if len(anim_samples) > 1:
                if end_tc > start_tc and (end_tc - start_tc) <= 1000:
                    frames = [float(f) for f in range(int(round(start_tc)), int(round(end_tc)) + 1)]
                    return sorted(set(float(t) for t in anim_samples) | set(frames))
                return sorted(float(t) for t in anim_samples)
            if end_tc > start_tc and (end_tc - start_tc) <= 1000 and anim_q and anim_q.JointTransformsMightBeTimeVarying():
                return [float(f) for f in range(int(round(start_tc)), int(round(end_tc)) + 1)]
            return [Usd.TimeCode.Default()]

        for idx, hg in enumerate(head_grooms):
            source_mode = str(hg.get('sourceMode') or 'file')
            attach_mode = str(hg.get('attachMode') or 'joint')
            groom_prims = []
            if source_mode == 'file':
                if not files:
                    continue
                dep_id = str(hg.get('dependencyId') or '').strip()
                groom_path = files.get(dep_id)
                if not groom_path:
                    continue
                if not os.path.isfile(groom_path):
                    raise ValueError(f'Head groom file does not exist: {groom_path}')
                src_stage = _open_source_stage(groom_path, reload=reload)
                keepalive.append(src_stage)
                if wrap_fn is not None:
                    norm_path = os.path.normcase(os.path.abspath(groom_path))
                    mtime = os.path.getmtime(groom_path)
                    wrapped = wrap_fn(
                        src_stage,
                        instanced=False,
                        norm_path=norm_path,
                        mtime=mtime,
                    )
                else:
                    wrapped = src_stage
                keepalive.append(wrapped)

                groom_prim_path = _character_generated_path(stage, root.GetPath(), 'HeadGroom', idx)
                groom_prim = UsdGeom.Xform.Define(stage, groom_prim_path).GetPrim()
                default_prim = wrapped.GetDefaultPrim()
                target_prim_path = (
                    default_prim.GetPath()
                    if default_prim and default_prim.IsValid()
                    else wrapped.GetPseudoRoot().GetChildren()[0].GetPath()
                )
                groom_prim.GetReferences().AddReference(
                    wrapped.GetRootLayer().identifier,
                    target_prim_path,
                )
                mark_reference_instanceable(groom_prim, wrapped, enable=False)
                groom_prims = [groom_prim]
            else:
                query = str(hg.get('targetQuery') or '').strip()
                matched = [
                    p for p in stage.Traverse()
                    if str(p.GetPath()) != '/Scene'
                    and p.IsA(UsdGeom.Xformable)
                    and not p.IsA(UsdSkel.Skeleton)
                    and not p.IsA(UsdSkel.Animation)
                    and _character_query_matches(query, str(p.GetPath()))
                ]
                groom_prims = _filter_outermost_prims(matched)
                if groom_prims:
                    referenced_prims.extend(groom_prims)
            if not groom_prims:
                continue

            if attach_mode == 'surface':
                head_mesh = _find_head_mesh_prim(
                    stage, hg.get('headMeshPath'), skel_cache, _resolve_skeleton(hg.get('skeletonPath')),
                )
                if not head_mesh:
                    continue
                skin_entry = None
                skel_query_for_mesh = None
                if head_mesh.HasAPI(UsdSkel.BindingAPI):
                    sq_skin = skel_cache.GetSkinningQuery(head_mesh)
                    if sq_skin:
                        skeleton = UsdSkel.BindingAPI(head_mesh).GetInheritedSkeleton()
                        if skeleton:
                            sq = skel_cache.GetSkelQuery(skeleton)
                            if sq:
                                bs_query = None
                                try:
                                    if sq_skin.HasBlendShapes():
                                        bs_query = UsdSkel.BlendShapeQuery(UsdSkel.BindingAPI(head_mesh))
                                except Exception:
                                    bs_query = None
                                skin_entry = (sq_skin, sq, bs_query)
                                skel_query_for_mesh = sq
                timecodes = _timecodes_for_skel_query(skel_query_for_mesh)
                curve_prims = []
                for gp in groom_prims:
                    for sub in Usd.PrimRange(gp):
                        if sub.IsActive() and sub.IsA(UsdGeom.BasisCurves):
                            curve_prims.append(sub)
                mesh_cache_key = str(head_mesh.GetPath())
                surface_cache = head_surface_caches.setdefault(mesh_cache_key, {'verts_def': {}})
                for cp in curve_prims:
                    _apply_surface_bound_groom(cp, head_mesh, timecodes, xform_cache, skin_entry, surface_cache=surface_cache)
                    bound_in_this_node.add(str(cp.GetPath()))
            else:
                target_skel = _resolve_skeleton(hg.get('skeletonPath'))
                if not target_skel:
                    continue
                skel_query = skel_cache.GetSkelQuery(UsdSkel.Skeleton(target_skel))
                if not skel_query:
                    continue
                joint_idx = _find_head_joint_index(skel_query.GetJointOrder(), hg.get('headJointName'))
                if joint_idx is None:
                    continue
                referenced_prims.append(target_skel)

                default_time = Usd.TimeCode.Default()
                xform_cache.SetTime(default_time)
                input_joints = skel_query.ComputeJointSkelTransforms(default_time)
                if input_joints is None or joint_idx >= len(input_joints):
                    continue
                input_head = input_joints[joint_idx] * xform_cache.GetLocalToWorldTransform(target_skel)
                world_to_head = input_head.GetInverse()
                for prim in groom_prims:
                    if prim.HasAPI(UsdSkel.BindingAPI):
                        rel = prim.GetRelationship('skel:skeleton')
                        if rel and rel.HasAuthoredTargets():
                            rel.ClearTargets(True)
                    input_world = xform_cache.GetLocalToWorldTransform(prim)
                    _author_rigid_attachment(
                        prim, target_skel, skel_query.GetJointOrder()[joint_idx], input_world * world_to_head,
                    )
                    rigid_grooms[prim.GetPath()] = prim
        if not skel_pose_changed:
            update_rigid_character_attachments(stage, rigid_grooms.values(), live_grooms=live_grooms)

    # Filter new accessory inputs at a merge. A single input and any composed
    # upstream Character already carry the complete set of retained prims.
    base_skel = _resolve_skeleton('')
    if base_skel:
        root.CreateRelationship(base_skeleton_rel).SetTargets([base_skel.GetPath()])
    if not single_sublayer and not node.get('_includeAllCharacterInputs'):
        base_branch_path = None
        if base_skel and base_skel.IsValid():
            parts = str(base_skel.GetPath()).split('/')
            if len(parts) >= 3 and parts[1] == 'Scene' and parts[2].startswith('Branch_'):
                base_branch_path = f'/Scene/{parts[2]}'
        if base_branch_path is None:
            for child in root.GetChildren():
                if child.GetName().startswith('Branch_'):
                    base_branch_path = str(child.GetPath())
                    break
        _prune_unreferenced_character_branches(stage, inherited_branches | {base_branch_path}, referenced_prims)

    if skel_pose_changed:
        update_rigid_character_attachments(stage, live_grooms=live_grooms)
    if deformed_surfaces:
        update_surface_bound_hair(stage, frame=0.0, all_timecodes=True, skip_paths=bound_in_this_node)
    return stage, keepalive


def export_character_body(request):
    import os
    import shutil
    import tempfile
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

    output_path = str(request.get('outputPath') or '').strip()
    if not output_path:
        raise ValueError('Select a destination .usd/.usda/.usdc path for animated body export')
    ext = os.path.splitext(output_path)[1].lower()
    if ext not in ('.usd', '.usda', '.usdc'):
        raise ValueError('Export path must end in .usd, .usda, or .usdc')

    graph = dict(request['graph'])
    target_id = graph.get('targetNodeId')
    # Strip clothCaches and headGrooms from the target Character node so we export only the body/props,
    # not previously simulated cloth caches or hair grooms.
    graph['nodes'] = [
        {
            **n,
            'character': {**(n.get('character') or {}), 'clothCaches': [], 'headGrooms': [], 'skinnedClothing': []},
        }
        if n.get('id') == target_id and n.get('operation') == 'character'
        else n
        for n in graph.get('nodes', [])
    ]

    stage, alive, _ = compile_graph(graph, reload=bool(request.get('reload', False)))
    start_tc = float(stage.GetStartTimeCode())
    end_tc = float(stage.GetEndTimeCode())
    if end_tc > start_tc and (end_tc - start_tc) <= 2000:
        timecodes = [float(f) for f in range(int(round(start_tc)), int(round(end_tc)) + 1)]
    else:
        timecodes = [Usd.TimeCode.Default()]

    skel_cache = UsdSkel.Cache()
    skin_bindings = {}
    root = stage.GetDefaultPrim()
    if root and root.IsValid() and root.IsA(UsdSkel.Root):
        skel_cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
    else:
        for p in stage.Traverse(Usd.TraverseInstanceProxies()):
            if p.IsA(UsdSkel.Root):
                skel_cache.Populate(UsdSkel.Root(p), Usd.TraverseInstanceProxies())

    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdSkel.BindingAPI):
            sq_skin = skel_cache.GetSkinningQuery(p)
            if sq_skin:
                rel = UsdSkel.BindingAPI(p).GetSkeletonRel()
                targets = rel.GetTargets() if rel else []
                skel_prim = stage.GetPrimAtPath(targets[0]) if targets else None
                if skel_prim and skel_prim.IsValid() and skel_prim.IsA(UsdSkel.Skeleton):
                    sq = skel_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                    if sq:
                        skin_bindings[str(p.GetPath())] = (sq_skin, sq)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix='orchflow_body_', suffix=ext, dir=out_dir)
    os.close(fd)
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    try:
        out_stage = Usd.Stage.CreateNew(tmp_path)
        out_root = UsdGeom.Xform.Define(out_stage, '/Body')
        out_stage.SetDefaultPrim(out_root.GetPrim())
        UsdGeom.SetStageUpAxis(out_stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(out_stage, 1.0)
        if len(timecodes) > 1:
            out_stage.SetStartTimeCode(timecodes[0])
            out_stage.SetEndTimeCode(timecodes[-1])

        xform_cache = UsdGeom.XformCache()
        mesh_count = 0
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not prim.IsActive() or not prim.IsA(UsdGeom.Mesh):
                continue
            src_mesh = UsdGeom.Mesh(prim)
            counts = src_mesh.GetFaceVertexCountsAttr().Get()
            indices = src_mesh.GetFaceVertexIndicesAttr().Get()
            if not counts or not indices:
                continue

            mesh_name = f'{prim.GetName()}_{mesh_count}' if out_stage.GetPrimAtPath(f'/Body/{prim.GetName()}') else prim.GetName()
            dst_mesh = UsdGeom.Mesh.Define(out_stage, f'/Body/{mesh_name}')
            dst_mesh.CreateFaceVertexCountsAttr().Set(counts)
            dst_mesh.CreateFaceVertexIndicesAttr().Set(indices)
            orient = src_mesh.GetOrientationAttr().Get()
            if orient:
                dst_mesh.CreateOrientationAttr().Set(orient)
            subdiv = src_mesh.GetSubdivisionSchemeAttr().Get()
            if subdiv:
                dst_mesh.CreateSubdivisionSchemeAttr().Set(subdiv)

            pts_attr = dst_mesh.CreatePointsAttr()
            skin_entry = skin_bindings.get(str(prim.GetPath()))
            for tc in timecodes:
                xform_cache.SetTime(tc)
                pts = src_mesh.GetPointsAttr().Get(tc)
                if not pts:
                    pts = src_mesh.GetPointsAttr().Get()
                if not pts:
                    continue
                if skin_entry is not None:
                    sq_skin, sq = skin_entry
                    xforms = sq.ComputeSkinningTransforms(tc)
                    if xforms:
                        mapper = sq_skin.GetJointMapper()
                        if mapper:
                            xforms = mapper.RemapTransforms(xforms)
                        pts = Vt.Vec3fArray(pts)
                        sq_skin.ComputeSkinnedPoints(xforms, pts, tc)
                        world_mat = xform_cache.GetLocalToWorldTransform(sq.GetPrim())
                    else:
                        world_mat = xform_cache.GetLocalToWorldTransform(prim)
                else:
                    world_mat = xform_cache.GetLocalToWorldTransform(prim)
                baked = Vt.Vec3fArray([Gf.Vec3f(world_mat.Transform(Gf.Vec3d(p))) for p in pts])
                pts_attr.Set(baked, tc)
            mesh_count += 1

        out_stage.GetRootLayer().Save()
        del out_stage
        shutil.move(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return {
        'path': output_path,
        'meshCount': mesh_count,
        'frameCount': len(timecodes),
        'startTimeCode': timecodes[0] if len(timecodes) > 1 else 0.0,
        'endTimeCode': timecodes[-1] if len(timecodes) > 1 else 0.0,
    }


def _safe_bridge_slug(name, fallback='scene'):
    import re
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', '_', str(name or '')).strip('._')
    return cleaned or fallback


def _interp_mat4(m0, m1, t):
    from pxr import Gf
    if t <= 0.0:
        return Gf.Matrix4d(m0)
    if t >= 1.0:
        return Gf.Matrix4d(m1)
    xf0 = Gf.Transform(m0)
    xf1 = Gf.Transform(m1)
    tr0, tr1 = xf0.GetTranslation(), xf1.GetTranslation()
    sc0, sc1 = xf0.GetScale(), xf1.GetScale()
    q0 = xf0.GetRotation().GetQuat()
    q1 = xf1.GetRotation().GetQuat()
    if Gf.Dot(q0, q1) < 0.0:
        q1 = -q1
    q = Gf.Slerp(t, q0, q1)
    tr = tr0 + (tr1 - tr0) * t
    sc = sc0 + (sc1 - sc0) * t
    out = Gf.Transform()
    out.SetScale(sc)
    out.SetRotation(Gf.Rotation(q))
    out.SetTranslation(tr)
    return out.GetMatrix()


def export_md_bridge_handoff(request):
    import json
    import math
    import time
    from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

    graph = dict(request['graph'])
    stage, alive, _ = compile_graph(graph, reload=bool(request.get('reload', False)))

    up_axis = str(request.get('upAxis') or 'Y').upper()
    meters_per_unit = float(request.get('metersPerUnit') or 0.001)
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0:
        meters_per_unit = 0.001
    extra_scale = float(request.get('scale') or 1.0)
    if not math.isfinite(extra_scale) or extra_scale <= 0:
        extra_scale = 1.0

    stage_mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    unit_scale = (stage_mpu * extra_scale) / meters_per_unit
    conv_mat = Gf.Matrix4d().SetScale(unit_scale)
    if up_axis == 'Z':
        rot = Gf.Matrix4d(1)
        rot.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
        conv_mat = conv_mat * rot

    selected_prefixes = resolve_handoff_selection(stage, request.get('selection'))

    tc = Usd.TimeCode(float(request['timeCode'])) if request.get('timeCode') is not None else Usd.TimeCode.Default()

    skel_cache = UsdSkel.Cache()
    skin_bindings = {}
    root = stage.GetDefaultPrim()
    if root and root.IsValid() and root.IsA(UsdSkel.Root):
        skel_cache.Populate(UsdSkel.Root(root), Usd.TraverseInstanceProxies())
    else:
        for p in stage.Traverse(Usd.TraverseInstanceProxies()):
            if p.IsA(UsdSkel.Root):
                skel_cache.Populate(UsdSkel.Root(p), Usd.TraverseInstanceProxies())

    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdSkel.BindingAPI):
            sq_skin = skel_cache.GetSkinningQuery(p)
            if sq_skin:
                rel = UsdSkel.BindingAPI(p).GetSkeletonRel()
                targets = rel.GetTargets() if rel else []
                skel_prim = stage.GetPrimAtPath(targets[0]) if targets else None
                if skel_prim and skel_prim.IsValid() and skel_prim.IsA(UsdSkel.Skeleton):
                    sq = skel_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                    if sq:
                        skin_bindings[str(p.GetPath())] = (sq_skin, sq)

    local_app_data = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    bridge_dir = os.path.join(local_app_data, 'Sublayer', 'md_bridge')
    os.makedirs(bridge_dir, exist_ok=True)
    req_out = str(request.get('outputDir') or '').strip()
    output_dir = os.path.abspath(req_out) if (req_out and os.path.isdir(req_out)) else bridge_dir

    slug = _safe_bridge_slug(request.get('baseName'), fallback='sublayer')
    export_format = str(request.get('format') or 'obj').lower()
    manifest_path = os.path.join(bridge_dir, 'handoff_manifest.json')
    tmp_manifest = f'{manifest_path}.{os.getpid()}.tmp'

    existing_manifest = {}
    node_id_str = str(request.get('nodeId') or '').strip()
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, 'r', encoding='utf-8') as ef:
                loaded_manifest = json.load(ef) or {}
            same_dir = os.path.normcase(os.path.abspath(str(loaded_manifest.get('outputDir') or ''))) == os.path.normcase(os.path.abspath(output_dir)) if loaded_manifest.get('outputDir') else False
            same_node = (str(loaded_manifest.get('nodeId') or '').strip() == node_id_str) if node_id_str else True
            if same_dir and same_node:
                existing_manifest = loaded_manifest
        except Exception:
            existing_manifest = {}

    if export_format == 'abc':
        from pxr import Sdf
        if not Sdf.FileFormat.FindByExtension('abc'):
            raise ValueError('Alembic export requires the upstream OpenUSD usdAbc plugin')
        ramp_frames = int(request.get('rampFrames') or 30)
        if ramp_frames < 1:
            ramp_frames = 30
        hold_frames = 2
        total_frames = ramp_frames + hold_frames
        abc_path = os.path.join(output_dir, f'{slug}_avatar_pose.abc')
        tmp_abc = f'{abc_path}.{os.getpid()}.tmp.abc'
        # MD's Alembic importer (and ImportFileW) defaults to Metres, unlike OBJ (mm).
        abc_conv_mat = Gf.Matrix4d().SetScale(stage_mpu * extra_scale)
        if up_axis == 'Z':
            rot_abc = Gf.Matrix4d(1)
            rot_abc.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
            abc_conv_mat = abc_conv_mat * rot_abc
        try:
            out_stage = Usd.Stage.CreateInMemory()
            out_root = UsdGeom.Xform.Define(out_stage, '/Body')
            out_stage.SetDefaultPrim(out_root.GetPrim())
            UsdGeom.SetStageUpAxis(out_stage, UsdGeom.Tokens.z if up_axis == 'Z' else UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(out_stage, 1.0)
            out_stage.SetStartTimeCode(0.0)
            out_stage.SetEndTimeCode(float(total_frames))
            out_stage.SetFramesPerSecond(24.0)
            out_stage.SetTimeCodesPerSecond(24.0)

            skel_pose_data = {}
            for _, sq in skin_bindings.values():
                spath = str(sq.GetPrim().GetPath())
                if spath in skel_pose_data:
                    continue
                skel = UsdSkel.Skeleton(sq.GetPrim())
                rest_local = list(skel.GetRestTransformsAttr().Get() or [])
                target_local = list(sq.ComputeJointLocalTransforms(tc) or [])
                bind_world = list(skel.GetBindTransformsAttr().Get() or [])
                topology = sq.GetTopology()
                if rest_local and target_local and bind_world and len(rest_local) == len(target_local) == len(bind_world):
                    bind_inv = [b.GetInverse() for b in bind_world]
                    skel_pose_data[spath] = (topology, rest_local, target_local, bind_inv, sq.GetPrim())

            xform_cache = UsdGeom.XformCache(tc)
            source_meshes = []
            combined_counts = []
            combined_indices = []
            v_offset = 0
            for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
                if not prim.IsActive() or not prim.IsA(UsdGeom.Mesh):
                    continue
                prim_path = str(prim.GetPath())
                if selected_prefixes is not None and not any(
                    prim_path == pref or prim_path.startswith(pref + '/')
                    for pref in selected_prefixes
                ):
                    continue
                src_mesh = UsdGeom.Mesh(prim)
                counts = src_mesh.GetFaceVertexCountsAttr().Get(tc) or src_mesh.GetFaceVertexCountsAttr().Get()
                indices = src_mesh.GetFaceVertexIndicesAttr().Get(tc) or src_mesh.GetFaceVertexIndicesAttr().Get()
                base_pts = src_mesh.GetPointsAttr().Get(tc) or src_mesh.GetPointsAttr().Get()
                if not counts or not indices or not base_pts:
                    continue
                combined_counts.extend(int(c) for c in counts)
                combined_indices.extend(v_offset + int(idx) for idx in indices)
                source_meshes.append((prim, prim_path, base_pts))
                v_offset += len(base_pts)

            mesh_count = len(source_meshes)
            if mesh_count == 0:
                raise ValueError('No active polygon meshes found to export to MD Bridge')

            dst_mesh = UsdGeom.Mesh.Define(out_stage, '/Body/Avatar')
            dst_mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
            dst_mesh.CreateFaceVertexCountsAttr().Set(combined_counts)
            dst_mesh.CreateFaceVertexIndicesAttr().Set(combined_indices)

            pts_attr = dst_mesh.CreatePointsAttr()
            ext_attr = dst_mesh.CreateExtentAttr()
            has_any_skin = any(prim_path in skin_bindings for _, prim_path, _ in source_meshes)
            frame_list = range(total_frames + 1) if has_any_skin else (0,)
            for f in frame_list:
                report_status(
                    f'frame {f}/{total_frames}',
                    {'kind': 'md-export', 'frame': f, 'totalFrames': total_frames},
                )
                t = 0.0 if f <= hold_frames else float(f - hold_frames) / float(ramp_frames)
                frame_pts = []
                # Precompute interpolated skinning transforms once per skeleton per frame.
                skel_xforms_frame = {}
                for prim, prim_path, base_pts in source_meshes:
                    skin_entry = skin_bindings.get(prim_path)
                    if skin_entry is not None:
                        sq_skin, sq = skin_entry
                        spath = str(sq.GetPrim().GetPath())
                        pose_info = skel_pose_data.get(spath)
                        if pose_info is not None:
                            topology, rest_local, target_local, bind_inv, skel_prim = pose_info
                            if spath not in skel_xforms_frame:
                                local_t = [_interp_mat4(rest_local[j], target_local[j], t) for j in range(len(rest_local))]
                                world_t = UsdSkel.ConcatJointTransforms(topology, local_t)
                                skel_xforms_frame[spath] = Vt.Matrix4dArray([bind_inv[j] * world_t[j] for j in range(len(bind_inv))])
                            skin_xforms = skel_xforms_frame[spath]
                            mapper = sq_skin.GetJointMapper()
                            if mapper:
                                skin_xforms = mapper.RemapTransforms(skin_xforms)
                            pts = Vt.Vec3fArray(base_pts)
                            sq_skin.ComputeSkinnedPoints(skin_xforms, pts, tc)
                            world_mat = xform_cache.GetLocalToWorldTransform(skel_prim) * abc_conv_mat
                        else:
                            pts = base_pts
                            world_mat = xform_cache.GetLocalToWorldTransform(prim) * abc_conv_mat
                    else:
                        pts = base_pts
                        world_mat = xform_cache.GetLocalToWorldTransform(prim) * abc_conv_mat
                    for p in pts:
                        frame_pts.append(Gf.Vec3f(world_mat.Transform(Gf.Vec3d(p))))
                pts_attr.Set(Vt.Vec3fArray(frame_pts), float(f))
                ext = UsdGeom.Boundable.ComputeExtentFromPlugins(dst_mesh, float(f))
                if ext:
                    ext_attr.Set(ext, float(f))
            report_status(
                'writing .abc...',
                {'kind': 'md-export', 'frame': total_frames, 'totalFrames': total_frames},
            )
            if not out_stage.GetRootLayer().Export(tmp_abc):
                raise ValueError(f'Unable to export Alembic pose ramp: {abc_path}')
            os.replace(tmp_abc, abc_path)

            manifest = {
                **existing_manifest,
                'handoffAbcPath': abc_path,
                'outputDir': output_dir,
                'nodeId': node_id_str,
                'baseName': slug,
                'upAxis': up_axis,
                'metersPerUnit': meters_per_unit,
                'scale': extra_scale,
                'meshCount': mesh_count,
                'rampFrames': ramp_frames,
                'handoffAbcExportedAt': int(time.time() * 1000),
            }
            with open(tmp_manifest, 'w', encoding='utf-8') as mf:
                json.dump(manifest, mf, indent=2)
            os.replace(tmp_manifest, manifest_path)
            return manifest
        finally:
            for tp in (tmp_abc, tmp_manifest):
                if os.path.exists(tp):
                    try:
                        os.remove(tp)
                    except OSError:
                        pass

    obj_path = os.path.join(output_dir, f'{slug}_avatar.obj')
    tmp_obj = f'{obj_path}.{os.getpid()}.tmp'

    xform_cache = UsdGeom.XformCache(tc)
    v_offset = 1
    vt_offset = 1
    vn_offset = 1
    mesh_count = 0

    try:
        with open(tmp_obj, 'w', encoding='utf-8') as out:
            out.write('# Sublayer MD Live Bridge Handoff\n')
            out.write(f'# UpAxis: {up_axis}, MetersPerUnit: {meters_per_unit}, Scale: {extra_scale}\n')
            for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
                if not prim.IsActive() or not prim.IsA(UsdGeom.Mesh):
                    continue
                prim_path = str(prim.GetPath())
                if selected_prefixes is not None and not any(
                    prim_path == pref or prim_path.startswith(pref + '/')
                    for pref in selected_prefixes
                ):
                    continue

                mesh = UsdGeom.Mesh(prim)
                counts = mesh.GetFaceVertexCountsAttr().Get(tc) or mesh.GetFaceVertexCountsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get(tc) or mesh.GetFaceVertexIndicesAttr().Get()
                pts = mesh.GetPointsAttr().Get(tc) or mesh.GetPointsAttr().Get()
                if not counts or not indices or not pts:
                    continue

                skin_entry = skin_bindings.get(prim_path)
                if skin_entry is not None:
                    sq_skin, sq = skin_entry
                    xforms = sq.ComputeSkinningTransforms(tc)
                    if xforms:
                        mapper = sq_skin.GetJointMapper()
                        if mapper:
                            xforms = mapper.RemapTransforms(xforms)
                        pts = Vt.Vec3fArray(pts)
                        sq_skin.ComputeSkinnedPoints(xforms, pts, tc)
                        world_mat = xform_cache.GetLocalToWorldTransform(sq.GetPrim()) * conv_mat
                    else:
                        world_mat = xform_cache.GetLocalToWorldTransform(prim) * conv_mat
                else:
                    world_mat = xform_cache.GetLocalToWorldTransform(prim) * conv_mat

                out.write(f'o {prim.GetName()}_{mesh_count}\n')
                for p in pts:
                    tp = world_mat.Transform(Gf.Vec3d(p))
                    out.write(f'v {tp[0]:.6f} {tp[1]:.6f} {tp[2]:.6f}\n')

                pv_api = UsdGeom.PrimvarsAPI(mesh)
                st_pv = pv_api.GetPrimvar('st')
                uv_vals = st_pv.Get(tc) if st_pv else None
                uv_idx = st_pv.GetIndices(tc) if (st_pv and st_pv.IsIndexed()) else None
                uv_interp = st_pv.GetInterpolation() if st_pv else None
                has_uv = bool(uv_vals) and len(uv_vals) > 0
                if has_uv:
                    for uv in uv_vals:
                        out.write(f'vt {uv[0]:.6f} {uv[1]:.6f}\n')

                normals = mesh.GetNormalsAttr().Get(tc) or mesh.GetNormalsAttr().Get()
                norm_interp = mesh.GetNormalsInterpolation() if normals else None
                has_norm = bool(normals) and len(normals) > 0
                if has_norm:
                    norm_mat = world_mat.GetInverse().GetTranspose()
                    for n in normals:
                        tn = norm_mat.TransformDir(Gf.Vec3d(n)).GetNormalized()
                        out.write(f'vn {tn[0]:.6f} {tn[1]:.6f} {tn[2]:.6f}\n')

                cursor = 0
                for c in counts:
                    c_int = int(c)
                    face_tokens = []
                    for k in range(c_int):
                        vi = int(indices[cursor + k])
                        v_str = str(v_offset + vi)
                        vt_str = ''
                        if has_uv:
                            if uv_interp == UsdGeom.Tokens.faceVarying:
                                ti = int(uv_idx[cursor + k]) if uv_idx is not None else (cursor + k)
                            elif uv_interp == UsdGeom.Tokens.vertex:
                                ti = int(uv_idx[vi]) if uv_idx is not None else vi
                            else:
                                ti = 0
                            if 0 <= ti < len(uv_vals):
                                vt_str = str(vt_offset + ti)
                        vn_str = ''
                        if has_norm:
                            if norm_interp == UsdGeom.Tokens.faceVarying:
                                ni = cursor + k
                            elif norm_interp == UsdGeom.Tokens.vertex:
                                ni = vi
                            else:
                                ni = 0
                            if 0 <= ni < len(normals):
                                vn_str = str(vn_offset + ni)
                        if vn_str:
                            face_tokens.append(f'{v_str}/{vt_str}/{vn_str}')
                        elif vt_str:
                            face_tokens.append(f'{v_str}/{vt_str}')
                        else:
                            face_tokens.append(v_str)
                    out.write('f ' + ' '.join(face_tokens) + '\n')
                    cursor += c_int

                v_offset += len(pts)
                if has_uv:
                    vt_offset += len(uv_vals)
                if has_norm:
                    vn_offset += len(normals)
                mesh_count += 1

        if mesh_count == 0:
            raise ValueError('No active polygon meshes found to export to MD Bridge')
        os.replace(tmp_obj, obj_path)

        manifest = {
            **existing_manifest,
            'handoffPath': obj_path,
            'outputDir': output_dir,
            'nodeId': node_id_str,
            'baseName': slug,
            'upAxis': up_axis,
            'metersPerUnit': meters_per_unit,
            'scale': extra_scale,
            'meshCount': mesh_count,
            'exportedAt': int(time.time() * 1000),
        }
        with open(tmp_manifest, 'w', encoding='utf-8') as mf:
            json.dump(manifest, mf, indent=2)
        os.replace(tmp_manifest, manifest_path)
    finally:
        for tp in (tmp_obj, tmp_manifest):
            if os.path.exists(tp):
                try:
                    os.remove(tp)
                except OSError:
                    pass

    return manifest


def inspect_stage_curves(request):
    from pxr import Usd, UsdGeom

    graph = request['graph']
    prev_skip = globals().get('_SKIP_SIMULATION', False)
    globals()['_SKIP_SIMULATION'] = True
    try:
        stage, alive, _ = compile_graph(graph, reload=bool(request.get('reload', False)))
    finally:
        globals()['_SKIP_SIMULATION'] = prev_skip
    curves = []
    meshes = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.BasisCurves):
            bc = UsdGeom.BasisCurves(prim)
            counts = bc.GetCurveVertexCountsAttr().Get()
            curves.append({
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
                'curveCount': int(len(counts)) if counts else 0,
                'instanceProxy': bool(prim.IsInstanceProxy()),
            })
        elif prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts_attr = mesh.GetPointsAttr()
            samples = pts_attr.GetTimeSamples() if pts_attr else []
            pts = pts_attr.Get(samples[0] if samples else Usd.TimeCode.Default()) if pts_attr else None
            meshes.append({
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
                'vertexCount': int(len(pts)) if pts else 0,
                'timeSampleCount': int(len(samples)),
                'instanceProxy': bool(prim.IsInstanceProxy()),
            })
        elif any(prim.IsA(t) for t in (UsdGeom.Sphere, UsdGeom.Cube, UsdGeom.Cylinder, UsdGeom.Capsule, UsdGeom.Cone)):
            meshes.append({
                'path': str(prim.GetPath()),
                'name': prim.GetName(),
                'vertexCount': 0,
                'timeSampleCount': 0,
                'instanceProxy': bool(prim.IsInstanceProxy()),
            })
    return {
        'curves': curves,
        'meshes': meshes,
        'startTimeCode': float(stage.GetStartTimeCode()),
        'endTimeCode': float(stage.GetEndTimeCode()),
    }


def apply_cache_edit(stage, cache_cfg, skip_deleted_paths=None):
    if not isinstance(cache_cfg, dict):
        return
    import os as _os, sys as _sys
    _here = globals().get('__file__')
    for _cand in (
        _os.environ.get('ORCHFLOW_WORKER_DIR'),
        _os.path.dirname(_os.path.abspath(_here)) if _here else None,
        _os.path.join(_os.getcwd(), 'worker'),
        r'e:\CODINGPROJECTS\Rust\Sublayer\worker',
    ):
        if _cand and _os.path.isdir(_cand) and _cand not in _sys.path:
            _sys.path.insert(0, _cand)
            break
    from cache_edit import apply_cache_edit as _apply_cache_edit
    _apply_cache_edit(stage, cache_cfg, skip_deleted_paths=skip_deleted_paths)


def update_surface_bound_hair(stage, frame=0.0, all_timecodes=False, skip_paths=None):
    """Evaluate saved barycentric bindings after downstream or live skeleton edits."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdSkel, Vt

    curves = [
        p for p in stage.Traverse()
        if not p.IsInstanceProxy()
        and p.IsA(UsdGeom.BasisCurves)
        and p.HasRelationship('sublayer:surfaceBinding:mesh')
        and (not skip_paths or str(p.GetPath()) not in skip_paths)
    ]
    if not curves:
        return []
    cache = UsdSkel.Cache()
    for prim in stage.Traverse():
        if prim.IsA(UsdSkel.Root):
            cache.Populate(UsdSkel.Root(prim), Usd.TraverseInstanceProxies())

    start_tc = stage.GetStartTimeCode() if stage.HasAuthoredTimeCodeRange() else 0.0
    end_tc = stage.GetEndTimeCode() if stage.HasAuthoredTimeCodeRange() else 0.0
    xforms = UsdGeom.XformCache(Usd.TimeCode(float(frame)))
    mesh_info = {}
    mesh_points = {}
    updates = []

    for prim in curves:
        targets = prim.GetRelationship('sublayer:surfaceBinding:mesh').GetTargets()
        if not targets:
            continue
        path = targets[0]
        if path not in mesh_info:
            mesh = stage.GetPrimAtPath(path)
            if not mesh or not mesh.IsA(UsdGeom.Mesh):
                mesh_info[path] = None
            else:
                binding = UsdSkel.BindingAPI(mesh)
                skeleton = binding.GetInheritedSkeleton()
                skin = cache.GetSkinningQuery(mesh)
                skel = cache.GetSkelQuery(skeleton) if skeleton else None
                entry = None
                if skin and skel:
                    bs = UsdSkel.BlendShapeQuery(binding) if binding.GetBlendShapeTargetsRel().GetTargets() else None
                    entry = (skin, skel, bs)
                mesh_info[path] = (mesh, skel, entry)
        info = mesh_info[path]
        if info is None:
            continue
        mesh, skel, entry = info

        triangles = np.asarray(prim.GetAttribute('sublayer:surfaceBinding:triangles').Get(), dtype=np.int32).reshape(-1, 3)
        bary = np.ascontiguousarray(prim.GetAttribute('sublayer:surfaceBinding:barycentric').Get(), dtype=np.float32)
        coords = np.ascontiguousarray(prim.GetAttribute('sublayer:surfaceBinding:coordinates').Get(), dtype=np.float32)
        if triangles.size == 0 or int(triangles.min()) < 0:
            raise ValueError(f'Surface binding topology changed for {prim.GetPath()}; rebind the groom')
        max_tri_idx = int(triangles.max())
        n_strands = len(triangles)
        n_verts = len(coords)

        curves_geom = UsdGeom.BasisCurves(prim)
        _clear_curve_reset_xform_stack(prim, xforms)
        pts_attr = curves_geom.GetPointsAttr()
        counts_attr = curves_geom.GetCurveVertexCountsAttr()
        counts_varying = bool(counts_attr.ValueMightBeTimeVarying())
        static_counts = None
        uniform_segs = 0
        strand_of_vert = None
        if not counts_varying:
            counts_vt = counts_attr.Get(Usd.TimeCode.Default())
            if not counts_vt:
                counts_vt = counts_attr.Get(Usd.TimeCode(float(frame)))
            static_counts = np.asarray(counts_vt, dtype=np.int32) if counts_vt else np.empty(0, dtype=np.int32)
            if len(static_counts) != n_strands or int(static_counts.sum()) != n_verts:
                raise ValueError(f'Surface binding topology changed for {prim.GetPath()}; rebind the groom')
            if len(static_counts) > 0 and bool(np.all(static_counts == static_counts[0])):
                uniform_segs = int(static_counts[0])
            else:
                strand_of_vert = np.repeat(np.arange(len(static_counts), dtype=np.int32), static_counts)

        static_inv_xf = None if _prim_xform_might_be_time_varying(prim) else xforms.GetLocalToWorldTransform(prim).GetInverse()

        if all_timecodes:
            anim_q = skel.GetAnimQuery() if skel is not None else None
            anim_samples = list(anim_q.GetJointTransformTimeSamples()) if anim_q is not None else []
            mesh_samples = list(UsdGeom.Mesh(mesh).GetPointsAttr().GetTimeSamples() or [])
            curve_samples = list(pts_attr.GetTimeSamples() or [])
            raw_samples = set(float(t) for t in anim_samples) | set(float(t) for t in mesh_samples) | set(float(t) for t in curve_samples)
            is_varying = bool(anim_q and anim_q.JointTransformsMightBeTimeVarying())
            if is_varying and end_tc > start_tc and (end_tc - start_tc) <= 1000:
                raw_samples.update(float(f) for f in range(int(round(start_tc)), int(round(end_tc)) + 1))
            numeric_tcs = sorted(raw_samples)
            is_animated = (len(anim_samples) > 1) or is_varying or (len(mesh_samples) > 1)
            if numeric_tcs:
                eval_tcs = [Usd.TimeCode(t) for t in numeric_tcs]
                if not is_animated:
                    eval_tcs.append(Usd.TimeCode.Default())
            else:
                eval_tcs = [Usd.TimeCode.Default()]
        else:
            eval_tcs = [Usd.TimeCode(float(frame))]

        last_points = None
        extent_attr = curves_geom.CreateExtentAttr()
        for tc in eval_tcs:
            tc_key = 'default' if tc.IsDefault() else float(tc.GetValue())
            cache_key = (path, tc_key)
            if cache_key not in mesh_points:
                xforms.SetTime(tc)
                mesh_points[cache_key] = np.ascontiguousarray(
                    _evaluate_mesh_world_points(mesh, tc, xforms, entry), dtype=np.float32
                )
            verts = mesh_points[cache_key]
            if max_tri_idx >= len(verts):
                raise ValueError(f'Surface binding topology changed for {prim.GetPath()}; rebind the groom')
            if counts_varying:
                counts_vt = counts_attr.Get(tc) or counts_attr.Get(Usd.TimeCode.Default())
                counts = np.asarray(counts_vt, dtype=np.int32)
                if len(counts) != n_strands or int(counts.sum()) != n_verts:
                    raise ValueError(f'Surface binding topology changed for {prim.GetPath()}; rebind the groom')
                t_uniform = int(counts[0]) if len(counts) > 0 and bool(np.all(counts == counts[0])) else 0
                t_strand = None if t_uniform > 0 else np.repeat(np.arange(len(counts), dtype=np.int32), counts)
            else:
                t_uniform = uniform_segs
                t_strand = strand_of_vert
            if static_inv_xf is not None:
                inverse = static_inv_xf
            else:
                xforms.SetTime(tc)
                inverse = xforms.GetLocalToWorldTransform(prim).GetInverse()
            points = _deform_bound_strands_to_local(
                verts, triangles, bary, coords, inverse,
                uniform_segs=t_uniform, strand_of_vert=t_strand,
            )
            pts_attr.Set(Vt.Vec3fArray.FromNumpy(points), tc)
            extent_attr.Set(
                Vt.Vec3fArray.FromNumpy(np.asarray([points.min(axis=0), points.max(axis=0)], dtype=np.float32)), tc)
            if prim.GetChildren():
                from hair_post_effect import refresh_guided_children
                updates.extend(refresh_guided_children(stage, prim, tc))
            last_points = points
        if last_points is not None:
            updates.append((str(prim.GetPath()), last_points))
    return updates


def _apply_hair_surface_binding(stage, cfg, frame=None):
    rows = cfg.get('surfaceBindings')
    if rows is None:
        return _apply_hair_surface_binding_row(stage, cfg, frame=frame)
    if not isinstance(rows, list) or len(rows) > 256:
        raise ValueError('Hair surface bindings must be a list of up to 256 rows')
    from pxr import UsdGeom
    ready = {}
    assigned = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Invalid hair surface binding row')
        query = resolve_hair_lock_query(stage, row.get('groomQuery')).strip()
        target = str(row.get('targetMeshPath') or '').strip()
        if not query or not target:
            continue
        mesh = stage.GetPrimAtPath(target)
        if not mesh or not mesh.IsA(UsdGeom.Mesh):
            raise ValueError(f'Surface binding target "{target}" must be a mesh prim')
        from hair_post_effect import is_generated_path as _is_generated_hair_path
        matched = [
            str(p.GetPath()) for p in stage.Traverse()
            if not p.IsInstanceProxy() and p.IsA(UsdGeom.BasisCurves)
            and not _is_generated_hair_path(p.GetPath())
            and _hair_query_matches(query, str(p.GetPath()), include_facial_on_wildcard=True)
        ]
        for path in matched:
            previous_target = assigned.get(path)
            if previous_target is not None and previous_target != target:
                raise ValueError(
                    f'Groom "{path}" matches surface binding rows targeting different meshes '
                    f'("{previous_target}" and "{target}"). Use non-overlapping groom selections.'
                )
            assigned[path] = target
            ready.setdefault(target, set()).add(path)
    bound = False
    for target, paths in ready.items():
        row_cfg = {**cfg, 'surfaceMeshPath': target}
        bound = _apply_hair_surface_binding_row(
            stage, row_cfg, explicit_query=True, frame=frame, matched_paths=paths
        ) or bound
    return bound


def _apply_hair_surface_binding_row(stage, cfg, explicit_query=False, frame=None, matched_paths=None):
    """Bind matching Hair/CreatedHair BasisCurves to a deforming surface mesh via barycentric triangle frames."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel, Vt

    surface_path = str(cfg.get('surfaceMeshPath') or '').strip()
    if not surface_path:
        return False

    mesh_prim = stage.GetPrimAtPath(surface_path)
    if not mesh_prim or not mesh_prim.IsValid() or not mesh_prim.IsA(UsdGeom.Mesh):
        raise ValueError(
            f'Surface binding target "{surface_path}" must be a mesh prim. '
            'Choose the deforming scalp or body mesh, not the generated hair curves.'
        )

    # Collect skinning / blendshape entry if the surface mesh is under a UsdSkel.Root
    skin_entry = None
    skel_cache = UsdSkel.Cache()
    for p in stage.Traverse():
        if p.IsA(UsdSkel.Root):
            skel_cache.Populate(UsdSkel.Root(p), Usd.TraverseInstanceProxies())
    try:
        binding = UsdSkel.BindingAPI(mesh_prim)
        skeleton = binding.GetInheritedSkeleton()
        skel_targets = [skeleton.GetPath()] if skeleton else []
        if skel_targets:
            skel_prim = stage.GetPrimAtPath(skel_targets[0])
            if skel_prim and skel_prim.IsValid() and skel_prim.IsA(UsdSkel.Skeleton):
                sq_skin = skel_cache.GetSkinningQuery(mesh_prim)
                sq = skel_cache.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                bs_query = None
                try:
                    bs_targets = binding.GetBlendShapeTargetsRel().GetTargets()
                    if bs_targets:
                        bs_query = UsdSkel.BlendShapeQuery(binding)
                except Exception:
                    bs_query = None
                if sq_skin and sq:
                    skin_entry = (sq_skin, sq, bs_query)
    except Exception:
        skin_entry = None

    # Gather timecodes from mesh point samples, skeleton animation, or stage/sim frame range
    sim_mode = str(cfg.get('simMode') or 'static').strip().lower()
    tc_set = set()
    mesh_samples = UsdGeom.Mesh(mesh_prim).GetPointsAttr().GetTimeSamples() or []
    for s in mesh_samples:
        tc_set.add(float(s))
    if skin_entry is not None:
        try:
            anim_q = skin_entry[1].GetAnimQuery()
            if anim_q:
                for s in (anim_q.GetJointTransformTimeSamples() or []):
                    tc_set.add(float(s))
                for s in (anim_q.GetBlendShapeWeightTimeSamples() or []):
                    tc_set.add(float(s))
        except Exception:
            pass
    if sim_mode == 'animated' and bool(cfg.get('simEnabled', False)):
        sf = int(round(float(cfg.get('startFrame', 1.0))))
        ef = int(round(float(cfg.get('endFrame', 48.0))))
        for f in range(sf, ef + 1):
            tc_set.add(float(f))
    elif not tc_set and stage.HasAuthoredTimeCodeRange():
        sf = int(round(float(stage.GetStartTimeCode())))
        ef = int(round(float(stage.GetEndTimeCode())))
        if ef >= sf and (ef - sf) <= 2000:
            for f in range(sf, ef + 1):
                tc_set.add(float(f))
    timecodes = [Usd.TimeCode(t) for t in sorted(tc_set)] or [Usd.TimeCode.Default()]
    xform_cache = UsdGeom.XformCache()

    # Bind both groom and target in the same evaluated pose. Default mesh
    # points on a skinned scalp are typically still in its bind pose.
    if frame is None:
        bind_tc = Usd.TimeCode.Default() if UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get() else timecodes[0]
    else:
        bind_tc = Usd.TimeCode(float(frame))

    tris = _triangulate_mesh_indices(mesh_prim)
    if tris.shape[0] == 0:
        return False
    verts_rest = _evaluate_mesh_world_points(mesh_prim, bind_tc, xform_cache, skin_entry)
    if verts_rest.shape[0] == 0:
        return False

    raw_query = resolve_hair_lock_query(stage, cfg.get('targetQuery')).strip()
    raw_low = raw_query.lower()
    from hair_post_effect import is_generated_path as _is_generated_hair_path
    curve_prims = []
    for prim in stage.Traverse():
        if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.BasisCurves) or _is_generated_hair_path(prim.GetPath()):
            continue
        p_str = str(prim.GetPath())
        is_created = (p_str == '/Scene/CreatedHair' or p_str.endswith('/CreatedHair'))
        if matched_paths is not None:
            if p_str in matched_paths:
                curve_prims.append(prim)
        elif is_created and not explicit_query:
            if '!/scene/createdhair' in raw_low or '!createdhair' in raw_low:
                continue
            curve_prims.append(prim)
        elif _hair_query_matches(raw_query, p_str, include_facial_on_wildcard=explicit_query):
            curve_prims.append(prim)

    if not curve_prims:
        return False

    centroids = (verts_rest[tris[:, 0]] + verts_rest[tris[:, 1]] + verts_rest[tris[:, 2]]) / 3.0
    SpatialPointGrid = _get_spatial_grid_cls()
    spatial_grid = SpatialPointGrid(centroids)
    verts_def_cache = {}
    bound_any = False
    for curves_prim in curve_prims:
        curves = UsdGeom.BasisCurves(curves_prim)
        counts = curves.GetCurveVertexCountsAttr().Get(bind_tc)
        pts_rest_vt = curves.GetPointsAttr().Get(bind_tc)
        if not counts or not pts_rest_vt:
            continue
        counts_np = np.asarray(counts, dtype=np.int32)
        total_verts = int(np.sum(counts_np))
        pts_rest_local = np.asarray(pts_rest_vt, dtype=np.float64)
        if pts_rest_local.shape[0] < total_verts or len(counts_np) == 0:
            continue
        pts_rest_local = pts_rest_local[:total_verts]

        xform_cache.SetTime(bind_tc)
        curves_world_rest = xform_cache.GetLocalToWorldTransform(curves_prim)
        rest_mat = np.asarray(curves_world_rest, dtype=np.float64)
        pts_world_rest = pts_rest_local @ rest_mat[:3, :3] + rest_mat[3, :3]

        root_offsets = np.zeros(len(counts_np), dtype=np.int32)
        if len(counts_np) > 1:
            root_offsets[1:] = np.cumsum(counts_np[:-1])
        roots_rest = pts_world_rest[root_offsets]

        tri_idx, bary = _bind_roots_to_triangles(roots_rest, verts_rest, tris, spatial_grid=spatial_grid)
        tris_sel = tris[tri_idx]

        v0_r, v1_r, v2_r, t_r, b_r, n_r = _triangle_frames(verts_rest, tris_sel)
        attach_rest = bary[:, 0:1] * v0_r + bary[:, 1:2] * v1_r + bary[:, 2:3] * v2_r

        strand_of_vert = np.repeat(np.arange(len(counts_np), dtype=np.int32), counts_np)
        rel_rest = pts_world_rest - attach_rest[strand_of_vert]
        c_t = np.sum(rel_rest * t_r[strand_of_vert], axis=-1, keepdims=True)
        c_b = np.sum(rel_rest * b_r[strand_of_vert], axis=-1, keepdims=True)
        c_n = np.sum(rel_rest * n_r[strand_of_vert], axis=-1, keepdims=True)

        # Persist the bind frame in the anonymous graph layer so downstream Pose
        # nodes can deform curves without rebinding them to their previous pose.
        persist_surface_binding(curves_prim, mesh_prim, tris_sel, bary, c_t, c_b, c_n)

        bary_f32 = np.ascontiguousarray(bary, dtype=np.float32)
        coords_f32 = np.concatenate(
            (
                np.asarray(c_t, dtype=np.float32).reshape(-1, 1),
                np.asarray(c_b, dtype=np.float32).reshape(-1, 1),
                np.asarray(c_n, dtype=np.float32).reshape(-1, 1),
            ),
            axis=1,
        )
        uniform_segs = int(counts_np[0]) if len(counts_np) > 0 and bool(np.all(counts_np == counts_np[0])) else 0
        static_inv_xf = None if _prim_xform_might_be_time_varying(curves_prim) else curves_world_rest.GetInverse()

        pts_attr = curves.CreatePointsAttr()
        extent_attr = curves.CreateExtentAttr()
        for tc in timecodes:
            tc_key = 'default' if tc.IsDefault() else float(tc.GetValue())
            if tc_key in verts_def_cache:
                verts_def_f32 = verts_def_cache[tc_key]
            else:
                verts_def = _evaluate_mesh_world_points(mesh_prim, tc, xform_cache, skin_entry, rest_only=False)
                verts_def_f32 = np.asarray(verts_def, dtype=np.float32)
                verts_def_cache[tc_key] = verts_def_f32
            if verts_def_f32.shape[0] != verts_rest.shape[0]:
                continue
            if static_inv_xf is not None:
                inv_xf = static_inv_xf
            else:
                xform_cache.SetTime(tc)
                inv_xf = xform_cache.GetLocalToWorldTransform(curves_prim).GetInverse()
            pts_local_def = _deform_bound_strands_to_local(
                verts_def_f32, tris_sel, bary_f32, coords_f32, inv_xf,
                uniform_segs=uniform_segs, strand_of_vert=strand_of_vert,
            )
            pts_attr.Set(Vt.Vec3fArray.FromNumpy(pts_local_def), tc)
            extent_attr.Set(Vt.Vec3fArray.FromNumpy(np.asarray([pts_local_def.min(axis=0), pts_local_def.max(axis=0)], dtype=np.float32)), tc)
        bound_any = True

    if bound_any and tc_set:
        if not stage.HasAuthoredTimeCodeRange() or stage.GetStartTimeCode() > timecodes[0].GetValue():
            stage.SetStartTimeCode(timecodes[0].GetValue())
        if not stage.HasAuthoredTimeCodeRange() or stage.GetEndTimeCode() < timecodes[-1].GetValue():
            stage.SetEndTimeCode(timecodes[-1].GetValue())
    return bound_any


def _apply_fur_per_item_cached(stage, fur_cfg, files, node_id, keepalive):
    """Evaluate each Fur groom entry independently with per-item USD layer caching."""
    import time as _time
    from pxr import Sdf, Usd, UsdGeom
    from fur_node import apply_fur
    import prim_item_cache as _pic

    grooms = fur_cfg.get('grooms') if isinstance(fur_cfg, dict) else None
    if not isinstance(grooms, list) or not grooms:
        return

    for entry in grooms:
        if not isinstance(entry, dict) or not entry.get('enabled', True):
            continue
        op_str = str(entry.get('outputPrimPath') or '').strip()
        if not op_str or not op_str.startswith('/'):
            safe_name = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in str(entry.get('name') or 'Fur'))
            op_str = f"/Scene/{safe_name or 'Fur'}"

        # Collect only the upstream prims this single groom reads
        dep_paths = []
        tq = str(entry.get('targetQuery') or entry.get('surfaceMeshPath') or '').strip()
        for p in stage.Traverse():
            if not p.IsValid() or not p.IsActive():
                continue
            p_str = str(p.GetPath())
            if p.IsA(UsdGeom.Mesh) and (not tq or tq.lower() in p_str.lower() or p_str == tq):
                dep_paths.append(p_str)
            elif str(entry.get('mode') or 'generate').strip().lower() == 'existing' and p.IsA(UsdGeom.BasisCurves):
                if not tq or tq.lower() in p_str.lower() or p_str == tq:
                    dep_paths.append(p_str)
        # Stamp any referenced texture dependencies for this groom
        tex_stamps = []
        for k, v in sorted(entry.items()):
            if isinstance(v, str) and v in files:
                fp = files[v]
                try:
                    st = os.stat(fp)
                    tex_stamps.append(f"{k}:{fp}:{st.st_size}:{st.st_mtime_ns}")
                except OSError:
                    tex_stamps.append(f"{k}:{fp}:missing")

        dep_fp = _pic.fingerprint_prims(stage, dep_paths)
        key = _pic.make_item_key("fur", op_str, entry, dep_fp, extra="|".join(tex_stamps))
        cached = _pic.get_cached_layer("fur", key)
        if cached is not None:
            _pic.attach_cached_layer(stage, cached, keepalive)
            continue

        item_layer = Sdf.Layer.CreateAnonymous(f"fur_item_{key[:8]}.usda")
        stage.GetRootLayer().subLayerPaths.insert(0, item_layer.identifier)
        keepalive.append(item_layer)
        t0 = _time.perf_counter()
        with Usd.EditContext(stage, item_layer):
            apply_fur(stage, {**fur_cfg, 'grooms': [entry]}, dep_paths=files, node_id=node_id)
        elapsed = _time.perf_counter() - t0
        _pic.put_cached_layer("fur", key, item_layer, elapsed_s=elapsed)


def has_foreign_hair_lock_scope(stage, graph):
    """Whether the legacy lock scope contains curves supplied by an upstream asset."""
    from pxr import UsdGeom

    local_ids = {
        str(lock["id"])
        for node in (graph or {}).get("nodes", [])
        if node.get("operation") == "hair"
        for lock in (node.get("hair") or {}).get("hairLocks") or []
        if isinstance(lock, dict) and lock.get("id")
    }
    scope = stage.GetPrimAtPath("/Scene/HairLocks_Groom")
    if scope:
        for child in scope.GetChildren():
            if not child.IsActive() or not child.IsA(UsdGeom.BasisCurves):
                continue
            attr = child.GetAttribute("sublayer:hairLockIds")
            ids = attr.Get() if attr else None
            if not ids or not set(map(str, ids)).issubset(local_ids):
                return True
    return False


def apply_hair(stage, hair_cfg, skip_deleted_paths=None, interactive_hair=False, keepalive=None, node_id="", downstream=False, frame=None):
    if globals().get('_SKIP_HAIR_GENERATION', False):
        return
    import math
    import time as _time
    from pxr import Sdf, Usd, UsdGeom, Vt

    def _skip_deleted(p_str):
        if not skip_deleted_paths or not p_str:
            return False
        norm = str(p_str).rstrip('/')
        if norm in skip_deleted_paths:
            return True
        for d in skip_deleted_paths:
            if norm.startswith(d + '/'):
                return True
        return False

    cfg = hair_cfg if isinstance(hair_cfg, dict) else {}
    eyebrow_cfg = cfg.get('eyebrow')
    eyelash_cfg = cfg.get('eyelash')
    hair_locks_cfg = cfg.get('hairLocks')
    from eyebrow_node import _sanitize_name
    lock_owner = f"Groom_{_sanitize_name(node_id)}" if node_id and (downstream or stage.GetPrimAtPath('/Scene/HairLocks_Groom')) else ""
    lock_scope = f"/Scene/HairLocks_{lock_owner or 'Groom'}"
    _has_brow = isinstance(eyebrow_cfg, dict) and len(eyebrow_cfg.get('points') or []) >= 2 and not _skip_deleted('/Scene/Eyebrow_Groom')
    _has_lash = isinstance(eyelash_cfg, dict) and (len(eyelash_cfg.get('upperPoints') or []) >= 2 or len(eyelash_cfg.get('lowerPoints') or []) >= 2) and not _skip_deleted('/Scene/Eyelash_Groom')
    _has_locks = isinstance(hair_locks_cfg, list) and any(isinstance(l, dict) and l.get('enabled', True) and len(l.get('points') or []) >= 2 for l in hair_locks_cfg) and not _skip_deleted(lock_scope)

    # Per-item (per-prim) cache lookup: keyed ONLY by this Hair node's config +
    # the specific curves/scalp/collider prims it actually reads (never by unrelated siblings).
    # The layer cache only restores USD opinions. Simulated hair also sets
    # stage metadata and initializes GPU state for subsequent brush strokes.
    _use_item_cache = (
        keepalive is not None
        and not interactive_hair
        and not cfg.get('simEnabled')
        and not _has_locks
        # Mesh-only fingerprints do not include the driving skeleton pose.
        and not (cfg.get('surfaceBindings') or cfg.get('surfaceMeshPath'))
        and not globals().get('_SKIP_SIMULATION', False)
    )
    _hair_cache_key = None
    _hair_item_layer = None
    _hair_t0 = _time.perf_counter()
    if _use_item_cache:
        try:
            import prim_item_cache as _pic
            _dep_paths = set()
            _raw_q = str(cfg.get('targetQuery') or '').strip()
            _binding_queries = [
                str(_row.get('groomQuery') or '').strip()
                for _row in (cfg.get('surfaceBindings') or [])
                if isinstance(_row, dict) and str(_row.get('groomQuery') or '').strip()
            ]
            for _p in stage.Traverse():
                if not _p.IsValid() or not _p.IsActive():
                    continue
                _ps = str(_p.GetPath())
                if _p.IsA(UsdGeom.BasisCurves) and (not _skip_deleted(_ps)):
                    if _hair_query_matches(_raw_q, _ps) or any(
                        _hair_query_matches(_bq, _ps, include_facial_on_wildcard=True)
                        for _bq in _binding_queries
                    ):
                        _dep_paths.add(_ps)
            if isinstance(cfg.get('surfaceMeshPath'), str) and cfg['surfaceMeshPath'].strip():
                _dep_paths.add(cfg['surfaceMeshPath'].strip())
            if isinstance(cfg.get('surfaceBindings'), list):
                for _row in cfg['surfaceBindings']:
                    if isinstance(_row, dict) and _row.get('targetMeshPath'):
                        _dep_paths.add(str(_row['targetMeshPath']).strip())
            for _sub in (eyebrow_cfg if _has_brow else None, eyelash_cfg if _has_lash else None):
                if isinstance(_sub, dict) and _sub.get('targetPrim'):
                    _dep_paths.add(str(_sub['targetPrim']).strip())
            if _has_locks:
                for _lk in hair_locks_cfg:
                    if isinstance(_lk, dict) and _lk.get('targetPrim'):
                        _dep_paths.add(str(_lk['targetPrim']).strip())
            _dep_fp = _pic.fingerprint_prims(stage, _dep_paths)
            _eff_cfg = {
                **cfg,
                "eyebrow": eyebrow_cfg if _has_brow else None,
                "eyelash": eyelash_cfg if _has_lash else None,
                "hairLocks": hair_locks_cfg if _has_locks else None,
            }
            _hair_cache_key = _pic.make_item_key(
                "hair",
                ",".join(sorted(_dep_paths)) or "/Scene/Hair_Groom",
                _eff_cfg,
                _dep_fp,
                extra=",".join(sorted(skip_deleted_paths)) if skip_deleted_paths else "",
            )
            _cached_hair = _pic.get_cached_layer("hair", _hair_cache_key)
            if _cached_hair is not None:
                _pic.attach_cached_layer(stage, _cached_hair, keepalive)
                return
            _hair_item_layer = Sdf.Layer.CreateAnonymous(f"hair_item_{_hair_cache_key[:8]}.usda")
            stage.GetRootLayer().subLayerPaths.insert(0, _hair_item_layer.identifier)
            if keepalive is not None:
                keepalive.append(_hair_item_layer)
        except Exception:
            _hair_cache_key = None
            _hair_item_layer = None

    _prev_edit_target = stage.GetEditTarget()
    if _hair_item_layer is not None:
        stage.SetEditTarget(Usd.EditTarget(_hair_item_layer))
    try:
        _apply_hair_body(stage, cfg, eyebrow_cfg, eyelash_cfg, hair_locks_cfg, _has_brow, _has_lash, _has_locks, skip_deleted_paths, _skip_deleted, lock_owner, frame, keepalive)
        if cfg.get("postEffect") is not None:
            from hair_post_effect import apply_guided_strands
            apply_guided_strands(stage, cfg, _hair_query_matches, node_id, _skip_deleted)
    finally:
        if _hair_item_layer is not None:
            stage.SetEditTarget(_prev_edit_target)
    if _hair_cache_key is not None and _hair_item_layer is not None:
        try:
            import prim_item_cache as _pic
            _pic.put_cached_layer("hair", _hair_cache_key, _hair_item_layer, elapsed_s=_time.perf_counter() - _hair_t0)
        except Exception:
            pass


def _apply_hair_body(stage, cfg, eyebrow_cfg, eyelash_cfg, hair_locks_cfg, _has_brow, _has_lash, _has_locks, skip_deleted_paths, _skip_deleted, lock_owner="", frame=None, keepalive=None):
    import math
    from pxr import Usd, UsdGeom, Vt
    if _has_brow or _has_lash or _has_locks:
        import os, sys
        _here = globals().get('__file__')
        for _cand in (
            os.environ.get('ORCHFLOW_WORKER_DIR'),
            os.path.dirname(os.path.abspath(_here)) if _here else None,
            os.path.join(os.getcwd(), 'worker'),
        ):
            if _cand and os.path.isdir(_cand) and _cand not in sys.path:
                sys.path.insert(0, _cand)
                break
        if _has_brow:
            from eyebrow_node import apply_eyebrow
            apply_eyebrow(stage, eyebrow_cfg)
        if _has_lash:
            from eyebrow_node import apply_eyelash
            apply_eyelash(stage, eyelash_cfg)
        if _has_locks:
            from eyebrow_node import apply_cached_hair_locks
            apply_cached_hair_locks(stage, hair_locks_cfg, lock_owner, Usd.TimeCode(float(frame or 0.0)), keepalive)
    width_mode = str(cfg.get('widthMode') or 'multiply')
    if width_mode not in ('multiply', 'set'):
        raise ValueError('Hair width mode must be multiply or set')
    width = float(cfg.get('width', 1.0))
    taper = float(cfg.get('taper', 0.0))
    root_scale = float(cfg.get('rootScale', 1.0))
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError('Hair width must be a finite positive number')
    if not math.isfinite(taper) or taper < 0.0 or taper > 1.0:
        raise ValueError('Hair taper must be between 0 and 1')
    if not math.isfinite(root_scale) or root_scale <= 0.0 or root_scale > 10.0:
        raise ValueError('Hair root scale must be between 0 and 10')

    sim_enabled = bool(cfg.get('simEnabled', False))
    surface_mesh_path = (
        any(isinstance(row, dict) and row.get('groomQuery') and row.get('targetMeshPath')
            for row in cfg['surfaceBindings'])
        if isinstance(cfg.get('surfaceBindings'), list)
        else str(cfg.get('surfaceMeshPath') or '').strip()
    )
    sim_mode = str(cfg.get('simMode') or 'static').strip().lower()
    width_is_identity = (
        width_mode == 'multiply'
        and abs(width - 1.0) < 1e-9
        and abs(taper) < 1e-9
        and abs(root_scale - 1.0) < 1e-9
    )
    if width_is_identity and not sim_enabled and not surface_mesh_path:
        return

    raw_query = str(cfg.get('targetQuery') or '').strip()

    evaluate_geometry = not globals().get('_SKIP_SIMULATION', False)
    if sim_enabled and evaluate_geometry:
        import os
        import sys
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
        from hair_sim import apply_hair_simulation
        hair_matcher = (
            (lambda query, path_str: (not _skip_deleted(path_str)) and _hair_query_matches(query, path_str))
            if skip_deleted_paths
            else _hair_query_matches
        )
        if sim_mode == 'groom_only':
            # Initialize the Warp interactive brush session with 0 settle steps (keeps real gravity for LivePhys).
            apply_hair_simulation(
                stage,
                {**cfg, 'simMode': 'static', 'settleSteps': 0},
                hair_matcher,
            )
            if surface_mesh_path:
                _apply_hair_surface_binding(stage, cfg, frame=frame)
        elif surface_mesh_path and sim_mode == 'animated':
            # Bake static groom/created hair first, bind to the deforming surface across frames,
            # then run animated GPU physics with roots locked to the moving surface.
            if cfg.get('groomDeltas'):
                apply_hair_simulation(stage, {**cfg, 'simMode': 'static', 'settleSteps': 1, 'gravity': 0.0}, hair_matcher)
            _apply_hair_surface_binding(stage, cfg, frame=frame)
            sim_cfg = {k: v for k, v in cfg.items() if k != 'groomDeltas'}
            apply_hair_simulation(stage, sim_cfg, hair_matcher)
        else:
            apply_hair_simulation(stage, cfg, hair_matcher)
            if surface_mesh_path:
                _apply_hair_surface_binding(stage, cfg, frame=frame)
    elif surface_mesh_path and evaluate_geometry:
        _apply_hair_surface_binding(stage, cfg, frame=frame)

    if not width_is_identity:
        _apply_hair_widths(stage, raw_query, width_mode, width, taper, root_scale)


def _apply_hair_widths(stage, raw_query, width_mode, width, taper, root_scale):
    from pxr import UsdGeom, Vt

    raw_query = resolve_hair_lock_query(stage, raw_query)

    has_profile = abs(taper) >= 1e-9 or abs(root_scale - 1.0) >= 1e-9
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.BasisCurves) or prim.IsInstanceProxy():
            continue
        if not _hair_query_matches(raw_query, str(prim.GetPath())):
            continue
        curves = UsdGeom.BasisCurves(prim)
        widths_attr = curves.GetWidthsAttr()
        orig_widths = widths_attr.Get() if widths_attr else None
        interp = curves.GetWidthsInterpolation()

        if not has_profile:
            if width_mode == 'set':
                curves.CreateWidthsAttr().Set(Vt.FloatArray([float(width)]))
                curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            else:
                if orig_widths is not None and len(orig_widths) > 0:
                    curves.CreateWidthsAttr().Set(Vt.FloatArray([float(w) * width for w in orig_widths]))
                else:
                    curves.CreateWidthsAttr().Set(Vt.FloatArray([float(width)]))
                    curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            continue

        counts = curves.GetCurveVertexCountsAttr().Get()
        if not counts or len(counts) == 0:
            if width_mode == 'set':
                curves.CreateWidthsAttr().Set(Vt.FloatArray([float(width * root_scale)]))
                curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            elif orig_widths is not None and len(orig_widths) > 0:
                curves.CreateWidthsAttr().Set(Vt.FloatArray([float(w) * width * root_scale for w in orig_widths]))
            continue

        import numpy as np

        counts_np = np.asarray(counts, dtype=np.int32)
        n_curves = len(counts_np)
        total_verts = int(counts_np.sum())
        if total_verts == 0:
            continue
        orig_np = np.asarray(orig_widths, dtype=np.float32) if orig_widths is not None else np.empty(0, dtype=np.float32)
        n_orig = len(orig_np)

        starts_np = np.zeros(n_curves, dtype=np.int32)
        if n_curves > 1:
            starts_np[1:] = np.cumsum(counts_np[:-1], dtype=np.int32)
        rep_counts = np.repeat(counts_np, counts_np)
        rep_starts = np.repeat(starts_np, counts_np)
        local_idx = np.arange(total_verts, dtype=np.int32) - rep_starts
        denom = np.maximum(rep_counts - 1, 1).astype(np.float32)
        t = np.where(rep_counts > 1, local_idx.astype(np.float32) / denom, np.float32(0.0))
        t_curve = np.power(t, np.float32(1.35))
        factor = np.float32(root_scale) * (np.float32(1.0) - t_curve) + np.float32(1.0 - taper) * t_curve

        if width_mode == 'set':
            base_w = np.full(total_verts, width, dtype=np.float32)
        else:
            if n_orig == 0:
                base_w = np.ones(total_verts, dtype=np.float32)
            elif interp == UsdGeom.Tokens.constant or n_orig == 1:
                base_w = np.full(total_verts, float(orig_np[0]), dtype=np.float32)
            elif interp == UsdGeom.Tokens.uniform and n_orig >= n_curves:
                base_w = np.repeat(orig_np[:n_curves], counts_np)
            elif (interp == UsdGeom.Tokens.vertex or (interp == UsdGeom.Tokens.varying and n_orig == total_verts)) and n_orig >= total_verts:
                base_w = orig_np[:total_verts]
            elif interp == UsdGeom.Tokens.varying:
                c_var_count = max(1, int(round(n_orig / float(max(n_curves, 1)))))
                curve_ids = np.repeat(np.arange(n_curves, dtype=np.int32), counts_np)
                local_var = np.minimum(c_var_count - 1, np.rint(t * max(0, c_var_count - 1)).astype(np.int32))
                src_idx = np.minimum(n_orig - 1, curve_ids * c_var_count + local_var)
                base_w = orig_np[src_idx]
            else:
                src_idx = np.minimum(np.arange(total_verts, dtype=np.int32), n_orig - 1)
                base_w = orig_np[src_idx]
            base_w = base_w * np.float32(width)

        new_widths_np = np.maximum(np.float32(0.0), base_w * factor).astype(np.float32)
        curves.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy(new_widths_np))
        curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)


def _read_vdb_grid_names(path):
    """Extract grid names from an OpenVDB file header without requiring pyopenvdb."""
    import struct
    names = []
    try:
        with open(path, 'rb') as f:
            magic = f.read(8)
            if magic != b' BDV\x00\x00\x00\x00':
                return ['density']
            file_ver, lib_major, lib_minor, has_grid_offsets = struct.unpack('<III?', f.read(13))
            f.read(36)  # UUID string
            if file_ver >= 224:
                pass
            # Read file-level metadata count
            meta_count = struct.unpack('<I', f.read(4))[0]
            for _ in range(min(meta_count, 256)):
                nlen = struct.unpack('<I', f.read(4))[0]
                f.read(nlen)
                tlen = struct.unpack('<I', f.read(4))[0]
                f.read(tlen)
                vlen = struct.unpack('<I', f.read(4))[0]
                f.read(vlen)
            grid_count = struct.unpack('<I', f.read(4))[0]
            for _ in range(min(grid_count, 64)):
                glen = struct.unpack('<I', f.read(4))[0]
                if glen == 0 or glen > 1024:
                    break
                gname = f.read(glen).decode('utf-8', errors='replace')
                names.append(gname)
                tlen = struct.unpack('<I', f.read(4))[0]
                f.read(tlen)  # grid type
                if file_ver >= 222:
                    ilen = struct.unpack('<I', f.read(4))[0]
                    f.read(ilen)  # instance parent
                # Grid stream offsets: gridPos (8), blockPos (8), endPos (8)
                grid_pos, block_pos, end_pos = struct.unpack('<qqq', f.read(24))
                if end_pos > f.tell():
                    f.seek(end_pos)
                else:
                    break
    except Exception:
        pass
    return names or ['density']


def _open_vdb_source_stage(path):
    from pxr import Sdf, Tf, Usd, UsdGeom, UsdVol

    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise ValueError(f'VDB file does not exist: {path}')
    stage = Usd.Stage.CreateInMemory('source-vdb.usda')
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    vol = UsdVol.Volume.Define(stage, '/Volume')
    stage.SetDefaultPrim(vol.GetPrim())

    grid_names = _read_vdb_grid_names(abs_path)
    used = set()
    for gname in grid_names:
        ident = Tf.MakeValidIdentifier(gname or 'density')
        if ident in used:
            ident += f'_{len(used)}'
        used.add(ident)
        field = UsdVol.OpenVDBAsset.Define(stage, f'/Volume/{ident}')
        field.CreateFieldNameAttr().Set(gname or 'density')
        field.CreateFilePathAttr().Set(Sdf.AssetPath(abs_path))
        rel_name = Tf.MakeValidIdentifier(gname or 'density')
        vol.CreateFieldRelationship(rel_name, field.GetPath())
    return stage


def _parse_mtl_file(mtl_path):
    materials = {}
    if not os.path.isfile(mtl_path):
        return materials
    base_dir = os.path.dirname(mtl_path)
    current = None
    with open(mtl_path, encoding='utf-8-sig', errors='replace') as stream:
        for raw_line in stream:
            line = raw_line.split('#', 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            tok = parts[0]
            vals = parts[1:]
            if tok == 'newmtl' and vals:
                name = ' '.join(vals)
                current = materials.setdefault(name, {})
            elif current is None:
                continue
            elif tok in ('Kd', 'Ks', 'Ke') and len(vals) >= 3:
                try:
                    current[tok] = tuple(float(x) for x in vals[:3])
                except ValueError:
                    pass
            elif tok in ('d', 'Ns', 'Ni', 'Pr', 'Pm') and vals:
                try:
                    current[tok] = float(vals[0])
                except ValueError:
                    pass
            elif tok == 'Tr' and vals:
                try:
                    current['d'] = max(0.0, min(1.0, 1.0 - float(vals[0])))
                except ValueError:
                    pass
            elif tok in ('map_Kd', 'map_Ks', 'map_Ke', 'map_d', 'map_Bump', 'map_bump', 'bump', 'map_Pr', 'map_Roughness', 'map_Pm', 'map_Metallic') and vals:
                # Handle optional MTL texture flags like -bm 1.0 before the filename
                tex_rel = vals[-1]
                tex_abs = os.path.abspath(os.path.join(base_dir, tex_rel))
                if os.path.isfile(tex_abs):
                    key = {
                        'bump': 'map_Bump',
                        'map_bump': 'map_Bump',
                        'map_Roughness': 'map_Pr',
                        'map_Metallic': 'map_Pm',
                    }.get(tok, tok)
                    current[key] = tex_abs.replace(os.sep, '/')
    return materials


def _open_obj_source_stage(path, *, unify_material=False, reload=False):
    import hashlib
    import math
    from collections import Counter
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        raise ValueError(f'OBJ file does not exist: {path}')
    base_dir = os.path.dirname(abs_path)

    norm_path = os.path.normcase(abs_path)
    st = os.stat(abs_path)
    mtl_candidates = set()
    mtl_sibling = os.path.splitext(abs_path)[0] + '.mtl'
    if os.path.isfile(mtl_sibling):
        mtl_candidates.add(os.path.normcase(os.path.abspath(mtl_sibling)))
    try:
        with open(abs_path, encoding='utf-8-sig', errors='replace') as hdr:
            for _ in range(64):
                hdr_line = hdr.readline()
                if not hdr_line:
                    break
                stripped = hdr_line.split('#', 1)[0].strip()
                if stripped.startswith('mtllib '):
                    mtl_ref = stripped[7:].strip()
                    if mtl_ref:
                        cand = os.path.abspath(os.path.join(base_dir, mtl_ref))
                        if os.path.isfile(cand):
                            mtl_candidates.add(os.path.normcase(cand))
                elif stripped.startswith(('v ', 'vt ', 'vn ', 'f ')):
                    break
    except OSError:
        pass
    mtl_stamps = []
    for mp in sorted(mtl_candidates):
        try:
            mst = os.stat(mp)
            mtl_stamps.append(f'{mp}:{mst.st_mtime_ns}:{mst.st_size}')
        except OSError:
            pass
    mtl_stamp = '|'.join(mtl_stamps) if mtl_stamps else 'none'
    path_hash = hashlib.sha256(norm_path.encode('utf-8')).hexdigest()[:12]
    obj_key = hashlib.sha256(
        f'v1|{norm_path}|{st.st_mtime_ns}|{st.st_size}|{mtl_stamp}|{int(bool(unify_material))}'.encode('utf-8')
    ).hexdigest()[:24]
    obj_cache_dir = _shared_cache_dir('obj')
    obj_cache_usdc = os.path.join(obj_cache_dir, f'{path_hash}_{obj_key}.usdc')
    if not reload and os.path.isfile(obj_cache_usdc):
        try:
            cached_stage = Usd.Stage.Open(obj_cache_usdc)
            if cached_stage is not None:
                _touch_cache_file(obj_cache_usdc)
                return cached_stage
        except Exception:
            try:
                os.remove(obj_cache_usdc)
            except OSError:
                pass

    points = []
    vcolors = []
    has_vcolors = False
    uvs = []
    normals = []
    objects = {}
    obj_name = 'Mesh'
    cur_mtl = None
    declared = {}
    mtl_defs = {}

    def idx(value, size):
        n = int(value)
        r = n - 1 if n > 0 else size + n
        if n == 0 or r < 0 or r >= size:
            raise ValueError('OBJ index outside declared array')
        return r

    def nums(tokens, count):
        res = [float(v) for v in tokens]
        if len(res) < count or not all(math.isfinite(v) for v in res):
            raise ValueError('Invalid OBJ coordinates')
        return res

    with open(abs_path, encoding='utf-8-sig', errors='replace') as stream:
        pending = ''
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.split('#', 1)[0].strip()
            if line.endswith('\\'):
                pending += line[:-1] + ' '
                continue
            line = pending + line
            pending = ''
            if not line:
                continue
            token, *values = line.split()
            try:
                if token == 'v':
                    v = nums(values, 3)
                    if len(v) == 4 and v[3] != 0:
                        v = [c / v[3] for c in v[:3]]
                    declared.setdefault(obj_name, []).append(len(points))
                    points.append((v[0], v[1], v[2]))
                    if len(v) >= 6:
                        has_vcolors = True
                        vcolors.append((v[3], v[4], v[5]))
                    else:
                        vcolors.append((1.0, 1.0, 1.0))
                elif token == 'vt':
                    v = nums(values, 1)
                    uvs.append((v[0], v[1] if len(v) > 1 else 0.0))
                elif token == 'vn':
                    v = nums(values, 3)
                    normals.append((v[0], v[1], v[2]))
                elif token in ('o', 'g') and values:
                    if token == 'o' or not objects:
                        obj_name = ' '.join(values) or 'Mesh'
                elif token == 'mtllib' and values:
                    mtl_path = os.path.abspath(os.path.join(base_dir, ' '.join(values)))
                    mtl_defs.update(_parse_mtl_file(mtl_path))
                elif token == 'usemtl' and values:
                    cur_mtl = ' '.join(values)
                elif token == 'f':
                    if len(values) < 3:
                        continue
                    face = []
                    for corner in values:
                        fields = corner.split('/')
                        if not fields[0]:
                            raise ValueError('Invalid OBJ face corner')
                        face.append((
                            idx(fields[0], len(points)),
                            idx(fields[1], len(uvs)) if len(fields) > 1 and fields[1] else None,
                            idx(fields[2], len(normals)) if len(fields) > 2 and fields[2] else None,
                        ))
                    objects.setdefault(obj_name, []).append((face, cur_mtl))
            except (ValueError, OverflowError) as error:
                raise ValueError(f'OBJ line {line_no}: {error}') from error

    if not objects:
        raise ValueError('OBJ contains no polygon meshes')

    if unify_material:
        use_counts = Counter(
            material
            for face_entries in objects.values()
            for _, material in face_entries
            if material in mtl_defs
        )
        # Prefer a diffuse atlas if the export also has color-only materials.
        chosen = max(use_counts, key=lambda name: ('map_Kd' in mtl_defs[name], use_counts[name]), default=None)
        mtl_defs = {'Garment': mtl_defs.get(chosen, {})}

    stage = Usd.Stage.CreateInMemory('source-obj.usda')
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/OBJ')
    stage.SetDefaultPrim(root.GetPrim())

    # Author MTL materials with a MaterialX surface for textured RTX previews.
    usd_materials = {}
    if mtl_defs:
        UsdGeom.Scope.Define(stage, '/OBJ/_Materials')
        used_mat_names = set()
        for mname, mdata in mtl_defs.items():
            mid = Tf.MakeValidIdentifier(mname)
            if mid in used_mat_names:
                mid += '_' + hashlib.sha256(mname.encode()).hexdigest()[:8]
            used_mat_names.add(mid)
            mat_path = f'/OBJ/_Materials/{mid}'
            mat = UsdShade.Material.Define(stage, mat_path)
            sh = UsdShade.Shader.Define(stage, f'{mat_path}/PreviewSurface')
            sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateOutput('surface', Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')

            kd = mdata.get('Kd', (0.8, 0.8, 0.8))
            sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*kd))
            if 'Pr' in mdata:
                rough = max(0.02, min(1.0, mdata['Pr']))
            elif 'Ns' in mdata:
                rough = max(0.04, min(1.0, math.sqrt(2.0 / (max(1.0, mdata['Ns']) + 2.0))))
            else:
                rough = 0.5
            sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(rough))
            if 'Pm' in mdata:
                sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(max(0.0, min(1.0, mdata['Pm'])))
            if 'd' in mdata:
                sh.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(max(0.0, min(1.0, mdata['d'])))
            if 'Ni' in mdata:
                sh.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(max(1.0, mdata['Ni']))
            if 'Ke' in mdata:
                sh.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mdata['Ke']))

            texture_slots = (
                ('map_Kd', 'diffuseColor', 'base_color', Sdf.ValueTypeNames.Color3f, 'color3', 'sRGB'),
                ('map_Pr', 'roughness', 'specular_roughness', Sdf.ValueTypeNames.Float, 'float', 'raw'),
                ('map_Pm', 'metallic', 'metalness', Sdf.ValueTypeNames.Float, 'float', 'raw'),
                ('map_d', 'opacity', 'opacity', Sdf.ValueTypeNames.Float, 'color3', 'raw'),
                ('map_Ke', 'emissiveColor', 'emission_color', Sdf.ValueTypeNames.Color3f, 'color3', 'sRGB'),
                ('map_Bump', 'normal', 'normal', Sdf.ValueTypeNames.Normal3f, 'vector3', 'raw'),
            )
            if any(key in mdata for key, *_ in texture_slots):
                surface = UsdShade.Shader.Define(stage, f'{mat_path}/StandardSurface')
                surface.CreateIdAttr('ND_standard_surface_surfaceshader')
                mat.CreateSurfaceOutput('mtlx').ConnectToSource(
                    surface.CreateOutput('out', Sdf.ValueTypeNames.Token)
                )
                surface.CreateInput('base', Sdf.ValueTypeNames.Float).Set(1.0)
                surface.CreateInput('base_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*kd))
                surface.CreateInput('specular_roughness', Sdf.ValueTypeNames.Float).Set(float(rough))
                if 'Pm' in mdata:
                    surface.CreateInput('metalness', Sdf.ValueTypeNames.Float).Set(sh.GetInput('metallic').Get())
                if 'd' in mdata:
                    surface.CreateInput('opacity', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(sh.GetInput('opacity').Get()))
                if 'Ni' in mdata:
                    surface.CreateInput('specular_IOR', Sdf.ValueTypeNames.Float).Set(sh.GetInput('ior').Get())
                if 'Ke' in mdata or 'map_Ke' in mdata:
                    surface.CreateInput('emission', Sdf.ValueTypeNames.Float).Set(1.0)
                if 'Ke' in mdata:
                    surface.CreateInput('emission_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mdata['Ke']))

                preview_uv = UsdShade.Shader.Define(stage, f'{mat_path}/PrimvarSt')
                preview_uv.CreateIdAttr('UsdPrimvarReader_float2')
                preview_uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
                preview_st = preview_uv.CreateOutput('result', Sdf.ValueTypeNames.Float2)
                mtlx_uv = UsdShade.Shader.Define(stage, f'{mat_path}/MtlxSt')
                mtlx_uv.CreateIdAttr('ND_geompropvalue_vector2')
                mtlx_uv.CreateInput('geomprop', Sdf.ValueTypeNames.String).Set('st')
                mtlx_st = mtlx_uv.CreateOutput('out', Sdf.ValueTypeNames.Float2)

                mtlx_types = {
                    'float': Sdf.ValueTypeNames.Float,
                    'color3': Sdf.ValueTypeNames.Color3f,
                    'vector3': Sdf.ValueTypeNames.Vector3f,
                }
                for slot_key, preview_input, mtlx_input, preview_type, mtlx_kind, colorspace in texture_slots:
                    tex_fp = mdata.get(slot_key)
                    if not tex_fp:
                        continue
                    asset = Sdf.AssetPath(tex_fp)
                    tex = UsdShade.Shader.Define(stage, f'{mat_path}/Tex_{preview_input}')
                    tex.CreateIdAttr('UsdUVTexture')
                    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(asset)
                    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(colorspace)
                    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(preview_st)
                    if preview_input == 'normal':
                        tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                        tex.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
                    preview_output = (
                        tex.CreateOutput('r', Sdf.ValueTypeNames.Float)
                        if preview_type == Sdf.ValueTypeNames.Float
                        else tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
                    )
                    sh.CreateInput(preview_input, preview_type).ConnectToSource(preview_output)

                    image = UsdShade.Shader.Define(stage, f'{mat_path}/MtlxTex_{preview_input}')
                    image.CreateIdAttr(f'ND_image_{mtlx_kind}')
                    file_input = image.CreateInput('file', Sdf.ValueTypeNames.Asset)
                    file_input.Set(asset)
                    file_input.GetAttr().SetColorSpace('srgb_texture' if colorspace == 'sRGB' else 'raw')
                    image.CreateInput('texcoord', Sdf.ValueTypeNames.Float2).ConnectToSource(mtlx_st)
                    mtlx_type = mtlx_types[mtlx_kind]
                    output = image.CreateOutput('out', mtlx_type)
                    if mtlx_input == 'normal':
                        normal = UsdShade.Shader.Define(stage, f'{mat_path}/MtlxNormalMap')
                        normal.CreateIdAttr('ND_normalmap_float')
                        normal.CreateInput('in', mtlx_type).ConnectToSource(output)
                        output = normal.CreateOutput('out', mtlx_type)
                    surface.CreateInput(mtlx_input, mtlx_type).ConnectToSource(output)
            usd_materials[mname] = mat

    used_names = set()
    for raw, face_entries in objects.items():
        ident = Tf.MakeValidIdentifier(raw)
        if ident in used_names:
            ident += '_' + hashlib.sha256(raw.encode()).hexdigest()[:12]
        used_names.add(ident)
        faces = [f for f, _ in face_entries]
        verts = sorted({c[0] for f in faces for c in f} | set(declared.get(raw, []))) if len(objects) > 1 else list(range(len(points)))
        remap = {v: i for i, v in enumerate(verts)}
        corners = [c for f in faces for c in f]
        mesh = UsdGeom.Mesh.Define(stage, f'/OBJ/{ident}')
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*points[v]) for v in verts]))
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([remap[c[0]] for c in corners])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        if has_vcolors:
            dc = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('displayColor', Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
            dc.Set(Vt.Vec3fArray([Gf.Vec3f(*vcolors[v]) for v in verts]))
        if all(c[1] is not None for c in corners) and corners:
            uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            uv.Set(Vt.Vec2fArray([Gf.Vec2f(*uvs[c[1]]) for c in corners]))
        if all(c[2] is not None for c in corners) and corners:
            mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*normals[c[2]]) for c in corners]))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

        if unify_material:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(usd_materials['Garment'])
            continue

        mtls_used = {m for _, m in face_entries if m in usd_materials}
        if len(mtls_used) == 1 and all(m in usd_materials for _, m in face_entries):
            only_mtl = next(iter(mtls_used))
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(usd_materials[only_mtl])
        elif mtls_used:
            by_mtl = {}
            for fi, (_, m) in enumerate(face_entries):
                if m in usd_materials:
                    by_mtl.setdefault(m, []).append(fi)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            for mname, face_indices in by_mtl.items():
                sub = UsdGeom.Subset.Define(stage, f'/OBJ/{ident}/mat_{Tf.MakeValidIdentifier(mname)}')
                sub.CreateElementTypeAttr(UsdGeom.Tokens.face)
                sub.CreateFamilyNameAttr(UsdShade.Tokens.materialBind)
                sub.CreateIndicesAttr(Vt.IntArray(face_indices))
                UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(usd_materials[mname])
    try:
        os.makedirs(obj_cache_dir, exist_ok=True)
        tmp_usdc = os.path.join(obj_cache_dir, f'{path_hash}_{obj_key}.{os.getpid()}.tmp.usdc')
        try:
            if stage.GetRootLayer().Export(tmp_usdc):
                os.replace(tmp_usdc, obj_cache_usdc)
                _cleanup_stale_source_cache(obj_cache_dir, path_hash, {os.path.basename(obj_cache_usdc)})
                _prune_disk_caches(keep_paths=(obj_cache_usdc,))
        finally:
            if os.path.exists(tmp_usdc):
                try:
                    os.remove(tmp_usdc)
                except OSError:
                    pass
    except Exception:
        pass
    return stage


def _reverse_face_varying_array(values, counts):
    import numpy as np

    n_vals = len(values)
    if n_vals == 0 or len(counts) == 0:
        return values
    counts_np = np.asarray(counts, dtype=np.int64)
    total = int(counts_np.sum())
    if total != n_vals:
        return values
    vt_type = type(values)
    first_k = int(counts_np[0])
    if first_k > 0 and bool(np.all(counts_np == first_k)):
        try:
            arr = np.asarray(values)
            if arr.ndim == 1:
                rev = np.ascontiguousarray(arr.reshape(-1, first_k)[:, ::-1].ravel())
            else:
                rev = np.ascontiguousarray(arr.reshape(-1, first_k, *arr.shape[1:])[:, ::-1].reshape(arr.shape))
            if hasattr(vt_type, 'FromNumpy'):
                return vt_type.FromNumpy(rev)
            return vt_type(rev.tolist())
        except Exception:
            pass
    # Mixed polygon counts fallback (tris + quads + n-gons)
    perm = np.empty(n_vals, dtype=np.int64)
    offset = 0
    for c in counts_np.tolist():
        end = offset + c
        perm[offset:end] = np.arange(end - 1, offset - 1, -1, dtype=np.int64)
        offset = end
    try:
        arr = np.asarray(values)
        rev = np.ascontiguousarray(arr[perm])
        if hasattr(vt_type, 'FromNumpy'):
            return vt_type.FromNumpy(rev)
        return vt_type(rev.tolist())
    except Exception:
        items = list(values)
        return vt_type([items[i] for i in perm.tolist()])


def _normalize_left_handed_meshes_in_layer(usdc_path):
    """Convert usdAbc leftHanded meshes to standard rightHanded USD winding.

    DCC tools such as Substance 3D Painter ignore UsdGeom.Mesh.orientation=leftHanded
    and compute normals from raw faceVertexIndices, turning Alembic garments inside-out.
    Reversing each face's corner order in faceVertexIndices and faceVarying primvars
    while setting orientation=rightHanded preserves identical OpenUSD semantics and
    fixes DCC interoperability.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usdc_path)
    if stage is None:
        return False

    def _counts_at(counts_attr, tc):
        c = counts_attr.Get(tc)
        if c:
            return c
        c = counts_attr.Get(Usd.TimeCode.Default())
        if c:
            return c
        samples = counts_attr.GetTimeSamples()
        return counts_attr.Get(Usd.TimeCode(samples[0])) if samples else None

    def _reverse_attr(attr, counts_attr):
        if not attr or not attr.HasAuthoredValue():
            return
        tcs = []
        if attr.Get(Usd.TimeCode.Default()) is not None:
            tcs.append(Usd.TimeCode.Default())
        for t in attr.GetTimeSamples():
            tcs.append(Usd.TimeCode(t))
        for tc in tcs:
            vals = attr.Get(tc)
            if vals is None or len(vals) == 0:
                continue
            counts = _counts_at(counts_attr, tc)
            if not counts:
                continue
            attr.Set(_reverse_face_varying_array(vals, counts), tc)

    modified = False
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        ori_attr = mesh.GetOrientationAttr()
        ori = ori_attr.Get(Usd.TimeCode.Default())
        if ori is None:
            ori_samples = ori_attr.GetTimeSamples()
            if ori_samples:
                ori = ori_attr.Get(Usd.TimeCode(ori_samples[0]))
        if ori != UsdGeom.Tokens.leftHanded:
            continue
        counts_attr = mesh.GetFaceVertexCountsAttr()
        _reverse_attr(mesh.GetFaceVertexIndicesAttr(), counts_attr)
        normals_attr = mesh.GetNormalsAttr()
        if normals_attr.HasAuthoredValue() and mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            _reverse_attr(normals_attr, counts_attr)
        for pv in UsdGeom.PrimvarsAPI(mesh).GetPrimvars():
            if pv.GetInterpolation() != UsdGeom.Tokens.faceVarying:
                continue
            if pv.IsIndexed():
                _reverse_attr(pv.GetIndicesAttr(), counts_attr)
            else:
                _reverse_attr(pv.GetAttr(), counts_attr)
        ori_attr.Clear()
        ori_attr.Set(UsdGeom.Tokens.rightHanded)
        modified = True

    if modified:
        stage.GetRootLayer().Save()
    return modified


def _open_alembic_source_stage(path, reload=False):
    import hashlib
    import subprocess
    from pxr import Sdf, Usd

    st = os.stat(path)
    norm_path = os.path.normcase(os.path.abspath(path))
    path_hash = hashlib.sha256(norm_path.encode('utf-8')).hexdigest()[:12]
    key = hashlib.sha256(f'v2-rh|{norm_path}|{st.st_mtime_ns}|{st.st_size}'.encode('utf-8')).hexdigest()[:24]
    cache_dir = _shared_cache_dir('alembic')
    os.makedirs(cache_dir, exist_ok=True)
    cache_usdc = os.path.join(cache_dir, f'{path_hash}_{key}.usdc')

    if reload or not os.path.isfile(cache_usdc):
        tmp_usdc = os.path.join(cache_dir, f'{path_hash}_{key}.{os.getpid()}.tmp.usdc')
        try:
            if Sdf.FileFormat.FindByExtension('abc'):
                abc_stage = Usd.Stage.Open(path)
                if abc_stage is None:
                    raise ValueError(f'Unable to open Alembic input with usdAbc: {path}')
                if not abc_stage.GetRootLayer().Export(tmp_usdc):
                    raise ValueError(f'Unable to export Alembic cache USD: {cache_usdc}')
            else:
                repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                imaging_python = next(
                    (
                        p
                        for p in (
                            os.environ.get('ORCHFLOW_IMAGING_PYTHON'),
                            os.path.join(repo_root, '.venv-imaging', 'Scripts', 'python.exe'),
                            os.environ.get('ORCHFLOW_PYTHON'),
                        )
                        if p and os.path.isfile(p)
                    ),
                    None,
                )
                if not imaging_python:
                    if os.path.isfile(cache_usdc):
                        tmp_usdc = None
                    else:
                        raise ValueError(
                            'Alembic support requires the upstream OpenUSD usdAbc plugin; it is missing from this runtime'
                        )
                if tmp_usdc is not None:
                    usd_root = os.environ.get('ORCHFLOW_USD_ROOT') or r'I:\AI\Sublayer\OpenUSD-runtime\25.08'
                    env = os.environ.copy()
                    py_path = os.path.join(usd_root, 'lib', 'python')
                    if os.path.isdir(py_path):
                        env['PYTHONPATH'] = py_path + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                    extra_paths = [
                        p
                        for p in (
                            os.path.join(usd_root, 'lib'),
                            os.path.join(usd_root, 'bin'),
                            os.path.join(usd_root, 'plugin', 'usd'),
                        )
                        if os.path.isdir(p)
                    ]
                    if extra_paths:
                        env['PATH'] = os.pathsep.join(extra_paths) + (os.pathsep + env['PATH'] if env.get('PATH') else '')
                    script = (
                        "import os, sys\n"
                        "usd_root = sys.argv[3]\n"
                        "if hasattr(os, 'add_dll_directory'):\n"
                        "    for d in (os.path.join(usd_root, 'lib'), os.path.join(usd_root, 'bin'), os.path.join(usd_root, 'plugin', 'usd')):\n"
                        "        if os.path.isdir(d):\n"
                        "            os.add_dll_directory(d)\n"
                        "from pxr import Sdf, Usd\n"
                        "if not Sdf.FileFormat.FindByExtension('abc'):\n"
                        "    raise RuntimeError('usdAbc plugin missing in imaging runtime')\n"
                        "s = Usd.Stage.Open(sys.argv[1])\n"
                        "if s is None:\n"
                        "    raise RuntimeError(f'Unable to open Alembic input: {sys.argv[1]}')\n"
                        "if not s.GetRootLayer().Export(sys.argv[2]):\n"
                        "    raise RuntimeError(f'Unable to export Alembic cache: {sys.argv[2]}')\n"
                    )
                    proc = subprocess.run(
                        [imaging_python, '-c', script, path, tmp_usdc, usd_root],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    if proc.returncode != 0 or not os.path.isfile(tmp_usdc):
                        detail = (proc.stderr or proc.stdout or '').strip()
                        raise ValueError(
                            f'Unable to convert Alembic input to cached USD ({path}): {detail or "usdAbc conversion failed"}'
                        )
            if tmp_usdc is not None:
                _normalize_left_handed_meshes_in_layer(tmp_usdc)
                os.replace(tmp_usdc, cache_usdc)
                _cleanup_stale_source_cache(cache_dir, path_hash, {os.path.basename(cache_usdc)})
                _prune_disk_caches(keep_paths=(cache_usdc,))
            else:
                _touch_cache_file(cache_usdc)
        finally:
            if tmp_usdc and os.path.exists(tmp_usdc):
                try:
                    os.remove(tmp_usdc)
                except OSError:
                    pass
    else:
        _touch_cache_file(cache_usdc)

    source = Usd.Stage.Open(cache_usdc)
    if source is None:
        raise ValueError(f'Unable to open cached Alembic USD: {cache_usdc}')
    if reload:
        source.Reload()
    return source


def _parse_goz_file(path):
    import struct

    if not os.path.isfile(path):
        raise ValueError(f'GoZ file does not exist: {path}')

    meshes = []
    current = None

    def _ensure_mesh():
        nonlocal current
        if current is None:
            current = {
                'name': 'Mesh',
                'points': [],
                'faces': [],
                'uvs': [],
                'polypaint': [],
                'mask': [],
                'polygroups': [],
                'diffuse_map': '',
                'displacement_map': '',
                'normal_map': '',
            }

    def _flush_mesh():
        nonlocal current
        if current is not None and (current['points'] or current['faces']):
            meshes.append(current)
        current = None

    with open(path, 'rb') as stream:
        header = stream.read(32)
        if len(header) < 32 or not header.startswith(b'GoZb'):
            raise ValueError(f'Not a valid GoZ binary file: {path}')

        while True:
            hdr = stream.read(16)
            if not hdr or len(hdr) < 16:
                break
            tag, length, count = struct.unpack('<IIQ', hdr)
            if tag == 0:
                _flush_mesh()
                continue
            if length < 16:
                raise ValueError(f'Invalid GoZ block length {length} for tag {tag:#x}')
            payload_len = length - 16
            payload = stream.read(payload_len) if payload_len > 0 else b''
            if len(payload) < payload_len:
                raise ValueError(f'Unexpected end of GoZ file in block {tag:#x}')

            if tag == 1:
                if current is not None and (current['points'] or current['faces']):
                    _flush_mesh()
                _ensure_mesh()
                raw_name = payload.split(b'\x00', 1)[0].decode('utf-8', errors='replace').strip()
                if raw_name.startswith('GoZMesh_'):
                    raw_name = raw_name[len('GoZMesh_'):]
                current['name'] = raw_name or 'Mesh'
            elif tag == 10001:
                _ensure_mesh()
                expected = count * 12
                if len(payload) < expected:
                    raise ValueError('Truncated GoZ vertex block')
                current['points'] = list(struct.iter_unpack('<3f', memoryview(payload)[:expected]))
            elif tag == 20001:
                _ensure_mesh()
                expected = count * 16
                if len(payload) < expected:
                    raise ValueError('Truncated GoZ face block')
                current['faces'] = [
                    (v0, v1, v2) if v3 < 0 else (v0, v1, v2, v3)
                    for v0, v1, v2, v3 in struct.iter_unpack('<4i', memoryview(payload)[:expected])
                ]
            elif tag == 25001:
                _ensure_mesh()
                expected = count * 32
                if len(payload) >= expected:
                    current['uvs'] = list(struct.iter_unpack('<8f', memoryview(payload)[:expected]))
            elif tag == 30001:
                _ensure_mesh()
                expected = count * 4
                if len(payload) >= expected:
                    current['polypaint'] = [
                        (r / 255.0, g / 255.0, b / 255.0)
                        for b, g, r, _ in struct.iter_unpack('<4B', memoryview(payload)[:expected])
                    ]
            elif tag == 40001:
                _ensure_mesh()
                if count > 0:
                    stride = len(payload) // count
                    if stride == 2:
                        current['mask'] = [
                            v[0] / 65535.0
                            for v in struct.iter_unpack('<H', memoryview(payload)[: count * 2])
                        ]
                    elif stride == 4:
                        current['mask'] = [
                            max(0.0, min(1.0, v[0]))
                            for v in struct.iter_unpack('<f', memoryview(payload)[: count * 4])
                        ]
                    elif stride == 1:
                        current['mask'] = [
                            v[0] / 255.0
                            for v in struct.iter_unpack('<B', memoryview(payload)[:count])
                        ]
            elif tag == 50001:
                _ensure_mesh()
                if count > 0:
                    stride = len(payload) // count
                    if stride == 2:
                        current['polygroups'] = [
                            v[0]
                            for v in struct.iter_unpack('<H', memoryview(payload)[: count * 2])
                        ]
                    elif stride == 4:
                        current['polygroups'] = [
                            v[0]
                            for v in struct.iter_unpack('<I', memoryview(payload)[: count * 4])
                        ]
            elif tag == 60001:
                _ensure_mesh()
                current['diffuse_map'] = payload.split(b'\x00', 1)[0].decode('utf-8', errors='replace').strip()
            elif tag == 70001:
                _ensure_mesh()
                current['displacement_map'] = payload.split(b'\x00', 1)[0].decode('utf-8', errors='replace').strip()
            elif tag == 80001:
                _ensure_mesh()
                current['normal_map'] = payload.split(b'\x00', 1)[0].decode('utf-8', errors='replace').strip()

    _flush_mesh()
    if not meshes:
        raise ValueError('GoZ file contains no polygon meshes')
    return meshes


def _open_goz_source_stage(path):
    import hashlib
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

    meshes = _parse_goz_file(path)
    base_dir = os.path.dirname(os.path.abspath(path))

    stage = Usd.Stage.CreateInMemory('source-goz.usda')
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/GoZ')
    stage.SetDefaultPrim(root.GetPrim())

    def _resolve_tex(tex_path):
        if not tex_path:
            return ''
        if os.path.isabs(tex_path):
            return os.path.abspath(tex_path)
        return os.path.abspath(os.path.join(base_dir, tex_path))

    used_names = set()
    mat_scope_created = False

    for entry in meshes:
        raw_name = entry['name'] or 'Mesh'
        ident = Tf.MakeValidIdentifier(raw_name)
        if ident in used_names:
            ident += '_' + hashlib.sha256(f'{raw_name}:{len(used_names)}'.encode()).hexdigest()[:8]
        used_names.add(ident)

        points = entry['points']
        faces = entry['faces']
        point_count = len(points)
        for face in faces:
            for idx in face:
                if idx < 0 or idx >= point_count:
                    raise ValueError(f'GoZ face index {idx} out of range for {point_count} vertices')

        mesh = UsdGeom.Mesh.Define(stage, f'/GoZ/{ident}')
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([idx for f in faces for idx in f])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        if points:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            zs = [p[2] for p in points]
            mesh.CreateExtentAttr(
                Vt.Vec3fArray([Gf.Vec3f(min(xs), min(ys), min(zs)), Gf.Vec3f(max(xs), max(ys), max(zs))])
            )

        if entry['uvs'] and len(entry['uvs']) == len(faces) and faces:
            st_vals = []
            for fi, face in enumerate(faces):
                uv8 = entry['uvs'][fi]
                for k in range(len(face)):
                    st_vals.append(Gf.Vec2f(uv8[2 * k], 1.0 - uv8[2 * k + 1]))
            uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                'st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            )
            uv.Set(Vt.Vec2fArray(st_vals))

        has_polypaint = bool(entry['polypaint']) and len(entry['polypaint']) == point_count
        if has_polypaint:
            dc = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                'displayColor', Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
            )
            dc.Set(Vt.Vec3fArray([Gf.Vec3f(*c) for c in entry['polypaint']]))

        if entry['mask'] and len(entry['mask']) == point_count:
            mk = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                'zbrush_mask', Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
            )
            mk.Set(Vt.FloatArray(entry['mask']))

        if entry['polygroups'] and len(entry['polygroups']) == len(faces):
            pg_primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                'zbrush_polygroup', Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform
            )
            pg_primvar.Set(Vt.IntArray(entry['polygroups']))
            by_pg = {}
            for fi, pg_id in enumerate(entry['polygroups']):
                by_pg.setdefault(pg_id, []).append(fi)
            if len(by_pg) > 1 or (len(by_pg) == 1 and next(iter(by_pg)) != 0):
                for pg_id, face_indices in sorted(by_pg.items()):
                    sub = UsdGeom.Subset.Define(stage, f'/GoZ/{ident}/polygroup_{pg_id}')
                    sub.CreateElementTypeAttr(UsdGeom.Tokens.face)
                    sub.CreateFamilyNameAttr('polygroup')
                    sub.CreateIndicesAttr(Vt.IntArray(face_indices))

        diff_path = _resolve_tex(entry['diffuse_map'])
        norm_path = _resolve_tex(entry['normal_map'])
        disp_path = _resolve_tex(entry['displacement_map'])
        if diff_path or norm_path or disp_path:
            if not mat_scope_created:
                UsdGeom.Scope.Define(stage, '/GoZ/_Materials')
                mat_scope_created = True
            mat_path = f'/GoZ/_Materials/{ident}_Mat'
            mat = UsdShade.Material.Define(stage, mat_path)
            sh = UsdShade.Shader.Define(stage, f'{mat_path}/PreviewSurface')
            sh.CreateIdAttr('UsdPreviewSurface')
            sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.5)
            sh.CreateOutput('surface', Sdf.ValueTypeNames.Token)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')

            reader = UsdShade.Shader.Define(stage, f'{mat_path}/PrimvarSt')
            reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
            reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)

            def _bind_goz_tex(tex_fp, tex_name, input_name, value_type, out_name, colorspace):
                tex = UsdShade.Shader.Define(stage, f'{mat_path}/{tex_name}')
                tex.CreateIdAttr('UsdUVTexture')
                tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tex_fp))
                tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(colorspace)
                tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
                tex.CreateOutput(out_name, value_type)
                sh.CreateInput(input_name, value_type).ConnectToSource(tex.ConnectableAPI(), out_name)

            if diff_path:
                _bind_goz_tex(diff_path, 'Tex_diffuseColor', 'diffuseColor', Sdf.ValueTypeNames.Color3f, 'rgb', 'sRGB')
            elif has_polypaint:
                dc_reader = UsdShade.Shader.Define(stage, f'{mat_path}/PrimvarDisplayColor')
                dc_reader.CreateIdAttr('UsdPrimvarReader_float3')
                dc_reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('displayColor')
                dc_reader.CreateOutput('result', Sdf.ValueTypeNames.Float3)
                sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    dc_reader.ConnectableAPI(), 'result'
                )

            if norm_path:
                _bind_goz_tex(norm_path, 'Tex_normal', 'normal', Sdf.ValueTypeNames.Normal3f, 'rgb', 'raw')
            if disp_path:
                _bind_goz_tex(disp_path, 'Tex_displacement', 'displacement', Sdf.ValueTypeNames.Float, 'r', 'raw')

            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    return stage


_ACTIVE_SUBLAYER_PROJECTS = set()


def _load_sublayer_project_graph(path, source_variable_overrides=None, follow_pin=False):
    import math
    try:
        with open(path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
    except Exception as e:
        raise ValueError(f'Unable to read Sublayer project ({path}): {e}') from e
    if not isinstance(raw, dict):
        raise ValueError(f'Sublayer project must be a JSON object: {path}')
    nodes = raw.get('nodes')
    edges = raw.get('edges') or []
    dependencies = list(raw.get('dependencies') or [])
    if not isinstance(nodes, list) or not nodes:
        raise ValueError(f'Sublayer project has no nodes: {path}')
    if not isinstance(edges, list):
        raise ValueError(f'Sublayer project has invalid edges: {path}')
    nodes = [
        node for node in nodes
        if not isinstance(node, dict)
        or (node['data'] if isinstance(node.get('data'), dict) else node).get('operation') not in ('comfyui', 'magi2')
    ]
    if not nodes:
        raise ValueError(f'Sublayer project has no USD nodes: {path}')

    # Support legacy v1 inline node paths if dependencies are absent.
    dep_ids = {d.get('id') for d in dependencies if isinstance(d, dict)}
    for n in nodes:
        data = n.get('data') if isinstance(n, dict) else None
        if not isinstance(data, dict):
            continue
        inline_path = data.get('path')
        if inline_path and not data.get('inputDependencyId'):
            syn_id = f'__inline_{n.get("id", len(dependencies))}'
            if syn_id not in dep_ids:
                dependencies.append({'id': syn_id, 'kind': 'usd', 'path': inline_path})
                dep_ids.add(syn_id)
            data['inputDependencyId'] = syn_id

    node_ids = {n.get('id') for n in nodes if isinstance(n, dict) and n.get('id')}
    incoming_counts = {nid: 0 for nid in node_ids}
    outgoing_counts = {nid: 0 for nid in node_ids}
    for e in edges:
        if not isinstance(e, dict):
            continue
        src, dst = e.get('source'), e.get('target')
        if src in outgoing_counts:
            outgoing_counts[src] += 1
        if dst in incoming_counts:
            incoming_counts[dst] += 1

    output_nodes = [
        n.get('id')
        for n in nodes
        if isinstance(n, dict) and n.get('data', {}).get('operation') == 'output' and n.get('id')
    ]
    connected_outputs = [nid for nid in output_nodes if incoming_counts.get(nid, 0) > 0]
    pinned_id = (raw.get('viewport') or {}).get('pinnedNodeId')
    leaf_nodes = [nid for nid in node_ids if outgoing_counts.get(nid, 0) == 0]

    if follow_pin:
        if pinned_id not in node_ids:
            raise ValueError(f'Pin an output node in the linked Sublayer project and save it: {path}')
        target_id = pinned_id
    elif connected_outputs:
        target_id = connected_outputs[0]
    elif output_nodes:
        target_id = output_nodes[0]
    elif pinned_id in node_ids:
        target_id = pinned_id
    elif leaf_nodes:
        target_id = leaf_nodes[0]
    else:
        target_id = nodes[-1].get('id')

    if target_id not in node_ids:
        raise ValueError(f'Sublayer project has no valid target node: {path}')

    global_values = {item['id']: item['value'] for item in raw.get('globalVariables') or []}
    for variable_id, value in (source_variable_overrides or {}).items():
        if variable_id in global_values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Invalid linked project variable value: {variable_id}')
            global_values[variable_id] = value

    compiled_nodes = []
    for n in nodes:
        if not isinstance(n, dict) or not n.get('id'):
            continue
        data = n.get('data') if isinstance(n.get('data'), dict) else n
        compiled_nodes.append({'id': n['id'], **data})

    return {
        'nodes': compiled_nodes,
        'edges': edges,
        'dependencies': dependencies,
        'targetNodeId': target_id,
        'proceduralGraph': raw.get('proceduralGraph'),
        'globalValues': global_values,
    }


def _sublayer_project_stamp(path, _seen=None):
    import hashlib
    norm_path = os.path.normcase(os.path.realpath(path))
    seen = set(_seen or ())
    if norm_path in seen:
        return f'cycle:{norm_path}'
    seen.add(norm_path)
    st = os.stat(norm_path)
    parts = [norm_path, str(st.st_mtime_ns), str(st.st_size)]
    try:
        with open(norm_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        deps = raw.get('dependencies') or []
        dep_entries = []
        _NON_USD_NATIVE_EXTS = {'.spp', '.zprj', '.zpac', '.zpr', '.ztl'}
        for d in deps:
            if not isinstance(d, dict):
                continue
            dp = d.get('path')
            if not isinstance(dp, str) or not dp.strip():
                continue
            ndp = os.path.normcase(os.path.realpath(dp))
            if os.path.splitext(ndp)[1].lower() in _NON_USD_NATIVE_EXTS:
                continue
            if os.path.exists(ndp):
                if os.path.splitext(ndp)[1].lower() in ('.sublayer', '.orchflow'):
                    dep_entries.append(f'{ndp}|{_sublayer_project_stamp(ndp, seen)}')
                else:
                    dst = os.stat(ndp)
                    dep_entries.append(f'{ndp}|{dst.st_mtime_ns}|{dst.st_size}')
                    if os.path.splitext(ndp)[1].lower() == '.obj':
                        mtl_sib = os.path.splitext(ndp)[0] + '.mtl'
                        if os.path.isfile(mtl_sib):
                            mst = os.stat(mtl_sib)
                            dep_entries.append(f'{mtl_sib}|{mst.st_mtime_ns}|{mst.st_size}')
            else:
                dep_entries.append(f'{ndp}|missing')
        for node in (raw.get('nodes') or []):
            ndata = node.get('data') if isinstance(node, dict) and isinstance(node.get('data'), dict) else node
            if not isinstance(ndata, dict):
                continue
            if ndata.get('operation') == 'blender':
                dep_entries.append(str(_generated_stage_cache_versions((ndata,))))
            np_raw = (ndata.get('nativePath') or '').strip()
            if np_raw:
                nnp = os.path.normcase(os.path.realpath(np_raw))
                if os.path.isfile(nnp):
                    nst = os.stat(nnp)
                    dep_entries.append(f'native:{nnp}|{nst.st_mtime_ns}|{nst.st_size}')
                else:
                    dep_entries.append(f'native:{nnp}|missing')
        parts.extend(sorted(dep_entries))
    except Exception:
        pass
    return hashlib.sha256('|'.join(parts).encode('utf-8')).hexdigest()[:24]


def _open_sublayer_source_stage(path, reload=False, source_variable_overrides=None, source_frame=None, follow_pin=False):
    import hashlib
    from pxr import Usd

    if not os.path.isfile(path):
        raise ValueError(f'Sublayer project file is missing: {path}')
    norm_path = os.path.normcase(os.path.realpath(path))
    if norm_path in _ACTIVE_SUBLAYER_PROJECTS:
        raise ValueError(f'Circular Sublayer project reference detected: {path}')

    if source_variable_overrides:
        sub_graph = _load_sublayer_project_graph(path, source_variable_overrides, follow_pin)
        # Variant files share the same link but each instance may have different values.
        variant = json.dumps(sub_graph['globalValues'], sort_keys=True)
    else:
        sub_graph = None
        variant = ''
    frame_tag = f':f={float(source_frame):.6f}' if source_frame is not None else ''
    target_tag = ':follow-pin' if follow_pin else ''
    path_hash = hashlib.sha256(f'v11:{norm_path}:{variant}{frame_tag}{target_tag}'.encode('utf-8')).hexdigest()[:12]
    stamp = _sublayer_project_stamp(norm_path)
    cache_dir = _shared_cache_dir('projects')
    os.makedirs(cache_dir, exist_ok=True)
    cache_usdc = os.path.join(cache_dir, f'{path_hash}_{stamp}.usdc')
    skip_persist = bool(globals().get('_SKIP_SIMULATION', False) or globals().get('_SKIP_HAIR_GENERATION', False))

    needs_rebuild = bool(reload or not os.path.isfile(cache_usdc))
    cached_source = None
    if not needs_rebuild:
        report_status(f"Loading cached project '{os.path.basename(path)}'...")
        cached_source = Usd.Stage.Open(cache_usdc)
        if cached_source is None:
            needs_rebuild = True
        else:
            tex_existing, tex_missing = _stage_cache_asset_deps(cached_source)
            if tex_missing:
                # Extracted GLB/temp cache textures referenced by this cached project
                # were evicted or cleared; rebuild so all textures are re-extracted.
                cached_source = None
                needs_rebuild = True
            else:
                _touch_cache_file(cache_usdc)
                for tex_p in tex_existing:
                    _touch_cache_file(tex_p)

    if needs_rebuild:
        report_status(f"Rebuilding imported project '{os.path.basename(path)}'...")
        _ACTIVE_SUBLAYER_PROJECTS.add(norm_path)
        tmp_usdc = os.path.join(cache_dir, f'{path_hash}_{stamp}.{os.getpid()}.tmp.usdc')
        try:
            sub_graph = sub_graph or _load_sublayer_project_graph(path, follow_pin=follow_pin)
            if source_frame is not None:
                compiled_stage, _keepalive, _ = compile_graph(sub_graph, reload=reload, frame=source_frame)
            else:
                compiled_stage, _keepalive, _ = compile_graph(sub_graph, reload=reload)
            tex_existing, _tex_missing = _stage_cache_asset_deps(compiled_stage)
            for tex_p in tex_existing:
                _touch_cache_file(tex_p)
            flattened = compiled_stage.Flatten(False)
            if skip_persist:
                if not flattened:
                    raise ValueError(f'Unable to flatten Sublayer project: {path}')
                return Usd.Stage.Open(flattened)
            if not flattened or not flattened.Export(tmp_usdc):
                raise ValueError(f'Unable to export Sublayer project cache: {cache_usdc}')
            os.replace(tmp_usdc, cache_usdc)
            _cleanup_stale_source_cache(cache_dir, path_hash, {os.path.basename(cache_usdc)})
            _prune_disk_caches(keep_paths=(cache_usdc, *tex_existing))
        finally:
            _ACTIVE_SUBLAYER_PROJECTS.discard(norm_path)
            if os.path.exists(tmp_usdc):
                try:
                    os.remove(tmp_usdc)
                except OSError:
                    pass
        source = Usd.Stage.Open(cache_usdc)
        if source is None:
            raise ValueError(f'Unable to open cached Sublayer project USD: {cache_usdc}')
        source.Reload()
        return source

    return cached_source


def _open_source_stage(
    path,
    reload=False,
    load_payloads=True,
    megascans_lod=0,
    megascans_resolution='auto',
    megascans_normal_convention='opengl',
    source_variable_overrides=None,
    source_project_follow_pin=False,
    source_frame=None,
    unify_obj_material=False,
):
    from pxr import Usd
    import megascans

    ext = os.path.splitext(path)[1].lower()
    if ext == '.bvh':
        from bvh_pose import open_bvh_stage
        return open_bvh_stage(path)
    if ext == '.abc':
        return megascans._ensure_static_default_samples(_open_alembic_source_stage(path, reload=reload))
    if ext == '.obj':
        return _open_obj_source_stage(path, unify_material=unify_obj_material, reload=reload)
    if ext == '.vdb':
        return _open_vdb_source_stage(path)
    if ext == '.goz':
        return _open_goz_source_stage(path)
    if ext == '.fbx':
        return megascans.open_fbx_source_stage(path)
    if ext in ('.gltf', '.glb'):
        return megascans.open_gltf_source_stage(path)
    if ext == '.json' and megascans.is_megascans_or_fab_json(path):
        return megascans.open_megascans_source_stage(
            path,
            open_stage_fn=_open_source_stage,
            lod=megascans_lod,
            resolution=megascans_resolution,
            normal_convention=megascans_normal_convention,
            reload=reload,
        )
    if ext in ('.sublayer', '.orchflow') or (ext == '.json' and source_project_follow_pin):
        return _open_sublayer_source_stage(path, reload=reload, source_variable_overrides=source_variable_overrides,
                                           source_frame=source_frame, follow_pin=source_project_follow_pin)
    stage_load = Usd.Stage.LoadAll if load_payloads else Usd.Stage.LoadNone
    source = Usd.Stage.Open(path, load=stage_load)
    if source is None:
        raise ValueError(f'Unable to open USD input: {path}')
    if reload:
        source.GetRootLayer().Reload(True)
        source.Reload()
    return source


def _check_source_conversion_cache(destination, cache_id):
    from pxr import Sdf
    layer = Sdf.Layer.OpenAsAnonymous(destination)
    if not layer or layer.customLayerData.get('sublayerSourceConversionId') != cache_id:
        raise ValueError('Only the USD cache generated for this Source node may be replaced or deleted')


def delete_source_conversion(request):
    destination = os.path.abspath(request['destination'])
    cache_id = request.get('cacheId')
    if not cache_id:
        raise ValueError('Source conversion cache identity is required')
    if os.path.exists(destination):
        _check_source_conversion_cache(destination, cache_id)
        os.remove(destination)
    return {'deleted': True}


def convert_source_to_usd(request):
    import tempfile
    from pxr import Usd
    path = request.get('path')
    destination = request.get('destination')
    if not isinstance(path, str) or not path.strip():
        raise ValueError('A source file path is required')
    if not isinstance(destination, str) or not destination.strip():
        raise ValueError('A destination USD path is required')
    destination = os.path.abspath(destination)
    ext = os.path.splitext(destination)[1].lower()
    if ext not in ('.usd', '.usda', '.usdc'):
        raise ValueError('Destination must be a .usd, .usda, or .usdc file')
    if os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(destination)):
        raise ValueError('The original Source file is protected')
    cache_id = request.get('cacheId')
    replace = bool(request.get('replace'))
    if cache_id and os.path.exists(destination):
        if not replace:
            raise ValueError('Choose a new destination for the Source USD cache')
        _check_source_conversion_cache(destination, cache_id)
    stage = _open_source_stage(path, reload=replace, load_payloads=True,
                               megascans_lod=request.get('megascansLod', 0),
                               megascans_resolution=request.get('megascansResolution', 'auto'),
                               megascans_normal_convention=request.get('megascansNormalConvention', 'opengl'),
                               source_variable_overrides=request.get('sourceVariableOverrides'),
                               source_project_follow_pin=bool(request.get('sourceProjectFollowPin')))
    out_dir = os.path.dirname(destination)
    os.makedirs(out_dir, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.sublayer-source-', suffix=ext, dir=out_dir)
    os.close(fd)
    try:
        flattened = stage.Flatten()
        if cache_id:
            flattened.customLayerData = {**flattened.customLayerData, 'sublayerSourceConversionId': cache_id}
        if not flattened.Export(temporary) or not Usd.Stage.Open(temporary):
            raise ValueError(f'Failed exporting converted USD to {destination}')
        if cache_id and os.path.exists(destination):
            if not replace:
                raise ValueError('The Source USD cache destination already exists')
            _check_source_conversion_cache(destination, cache_id)
        if cache_id and not replace:
            # Windows rename fails if a destination is created concurrently.
            os.rename(temporary, destination)
        else:
            os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return {'exported': destination, 'destination': destination,
            'primCount': sum(1 for _ in stage.Traverse()),
            'sourceFormat': os.path.splitext(path)[1].lstrip('.').lower()}


def _pose_dependency_stamps(node, files):
    result = []
    for entry in (node.get('pose') or {}).get('entries', []):
        did = entry.get('dependencyId')
        if did:
            path = os.path.normcase(os.path.realpath(files.get(did, '')))
            stat = os.stat(path) if os.path.isfile(path) else None
            result.append((did, path, stat.st_mtime_ns if stat else 0, stat.st_size if stat else 0))
    return result


def instancer_root(node_id):
    return '/Scene/Instancer_' + str(node_id).encode('utf-8').hex()


def apply_instancer(stage, upstream, node, keepalive):
    """Manual reference placements. Only anonymous layers are authored."""
    import math
    import re
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel
    cfg = node.get('instancer') or {}
    items = cfg.get('instances') or []
    if len(items) > 100000:
        raise ValueError('Instancer supports at most 100,000 placements')
    root_path = instancer_root(node['id'])
    if upstream.GetPrimAtPath(root_path):
        raise ValueError('Instancer namespace collides with an upstream prim')
    prototypes = {}
    ids = set()
    for item in items:
        ident = item.get('id', '')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', ident) or ident in ids:
            raise ValueError('Instancer IDs must be unique and valid')
        ids.add(ident)
        source_path = Sdf.Path(item.get('sourcePath', ''))
        if not source_path.IsAbsolutePath() or not source_path.IsPrimPath() or source_path == Sdf.Path.absoluteRootPath:
            raise ValueError('Instancer source must be an absolute prim path')
        source = upstream.GetPrimAtPath(source_path)
        if not source or not source.IsActive():
            raise ValueError(f'Instancer source is missing: {source_path}. Relink or remove its placements.')
        while source.IsInstanceProxy():
            source = source.GetParent()
        source_path = source.GetPath()
        if not UsdGeom.Xformable(source) or source.IsA(UsdGeom.PointInstancer):
            raise ValueError(f'Instancer needs a transformable object or containing instance: {source_path}')
        if any(p.IsA(UsdSkel.Root) or p.IsA(UsdSkel.Skeleton) or bool(UsdSkel.BindingAPI(p).GetInheritedSkeleton()) for p in Usd.PrimRange(source, Usd.TraverseInstanceProxies())):
            raise ValueError('Instancer does not support skeletal subtrees; select a static object')
        t = item.get('transform') or {}
        for field, default in [('translation', [0,0,0]), ('rotation', [0,0,0]), ('scale', [1,1,1])]:
            values = t.get(field, default)
            if len(values) != 3 or not all(math.isfinite(float(v)) and (field != 'scale' or float(v) > 0) for v in values):
                raise ValueError('Instancer transforms must be finite with positive scale')
        if source_path not in prototypes:
            prototype = Usd.Stage.CreateInMemory('instancer-prototype.usda')
            proto_root = UsdGeom.Xform.Define(prototype, '/Prototype').GetPrim()
            content = prototype.DefinePrim('/Prototype/Content')
            content.GetReferences().AddReference(upstream.GetRootLayer().identifier, source_path)
            # A private prototype can author inherited materials before being instanced.
            if content.IsInstance() or source.IsInstance():
                proto_root.SetCustomDataByKey('sublayer:nativeInstanced', True)
                if content.IsInstance():
                    content.SetInstanceable(False)
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            world = cache.GetLocalToWorldTransform(source)
            origin = world.ExtractTranslation()
            basis = Gf.Matrix4d(world)
            basis.SetTranslateOnly(Gf.Vec3d(0))
            xf = UsdGeom.Xformable(content)
            xf.ClearXformOpOrder()
            content_op = xf.AddTransformOp()
            content_op.Set(basis)
            xf.SetResetXformStack(False)
            sample_times = set()
            ancestor = source
            while ancestor and not ancestor.IsPseudoRoot():
                ancestor_xf = UsdGeom.Xformable(ancestor)
                if ancestor_xf:
                    sample_times.update(ancestor_xf.GetTimeSamples())
                ancestor = ancestor.GetParent()
            origins = {}
            for sample in sorted(sample_times):
                world_sample = UsdGeom.XformCache(Usd.TimeCode(sample)).GetLocalToWorldTransform(source)
                origins[sample] = world_sample.ExtractTranslation()
                basis_sample = Gf.Matrix4d(world_sample)
                basis_sample.SetTranslateOnly(Gf.Vec3d(0))
                content_op.Set(basis_sample, sample)
            materials = {}
            for prim in Usd.PrimRange(source, Usd.TraverseInstanceProxies()):
                bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if not bound:
                    continue
                material_path = bound.GetPath()
                if material_path not in materials:
                    dest = '/Prototype/Materials/M_' + hashlib.sha256(str(material_path).encode()).hexdigest()[:16]
                    material = UsdShade.Material.Define(prototype, dest)
                    material.GetPrim().GetReferences().AddReference(upstream.GetRootLayer().identifier, material_path)
                    materials[material_path] = material
                dest_path = Sdf.Path('/Prototype/Content').AppendPath(prim.GetPath().MakeRelativePath(source_path)) if prim != source else Sdf.Path('/Prototype/Content')
                target = prototype.GetPrimAtPath(dest_path)
                if target.IsInstanceProxy():
                    # Never silently de-instance nested source geometry for material edits.
                    existing, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
                    if not existing:
                        raise ValueError(f'Instancer cannot preserve an external material binding inside nested instance {prim.GetPath()}')
                    continue
                UsdShade.MaterialBindingAPI.Apply(target).Bind(materials[material_path])
            # Inherited constant primvars and visibility survive the removed parent chain.
            for pv in UsdGeom.PrimvarsAPI(source).FindPrimvarsWithInheritance():
                if pv.GetPrimvarName() not in [p.GetPrimvarName() for p in UsdGeom.PrimvarsAPI(content).GetPrimvars()]:
                    new_pv = UsdGeom.PrimvarsAPI(content).CreatePrimvar(pv.GetPrimvarName(), pv.GetTypeName(), pv.GetInterpolation(), pv.GetElementSize())
                    new_pv.Set(pv.ComputeFlattened())
            UsdGeom.Imageable(content).CreateVisibilityAttr().Set(UsdGeom.Imageable(source).ComputeVisibility())
            keepalive.append(prototype)
            prototypes[source_path] = (prototype, origin, origins)
        prototype, origin, origins = prototypes[source_path]
        path = root_path + '/I_' + ident.encode().hex()
        wrapper = UsdGeom.Xform.Define(stage, path)
        translation = t.get('translation', [0,0,0])
        op = wrapper.AddTransformOp()
        def placement_matrix(source_origin, time):
            parent = UsdGeom.XformCache(time).GetLocalToWorldTransform(upstream.GetPrimAtPath('/Scene'))
            if abs(parent.GetDeterminant()) < 1e-12:
                raise ValueError('Instancer cannot place objects under a singular upstream transform')
            value = dict(t)
            value['translation'] = [float(source_origin[i]) + float(translation[i]) for i in range(3)]
            return _build_transform_matrix(value) * parent.GetInverse()
        op.Set(placement_matrix(origin, Usd.TimeCode.Default()))
        for sample, sample_origin in origins.items():
            op.Set(placement_matrix(sample_origin, Usd.TimeCode(sample)), sample)
        prim = wrapper.GetPrim()
        prim.SetCustomDataByKey('orchflowInstancer', {'nodeId': str(node['id']), 'id': ident, 'sourcePath': str(source_path), 'translation': Gf.Vec3d(*translation)})
        if not item.get('visible', True):
            UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        content = stage.DefinePrim(path + '/Instance')
        content.GetReferences().AddReference(prototype.GetRootLayer().identifier, '/Prototype')
        content.SetInstanceable(True)


def instancer_handles(stage, frame=0):
    from pxr import UsdGeom, Usd
    if stage is None:
        return []
    cache = UsdGeom.XformCache(Usd.TimeCode(float(frame)))
    result = []
    for prim in stage.Traverse():
        data = prim.GetCustomDataByKey('orchflowInstancer')
        if data:
            result.append({'nodeId': data['nodeId'], 'id': data['id'], 'path': str(prim.GetPath()), 'sourcePath': data['sourcePath'], 'origin': list(cache.GetLocalToWorldTransform(prim).ExtractTranslation()), 'translation': list(data['translation'])})
    return result


def instancer_pick_target(stage, path, frame=0):
    """Resolve renderer proxy hits to editable object roots and world pivots."""
    from pxr import Usd, UsdGeom, UsdSkel
    if not stage or not path:
        return None
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return None
    while prim.IsInstanceProxy():
        prim = prim.GetParent()
    if not UsdGeom.Xformable(prim) or prim.IsA(UsdGeom.PointInstancer):
        return {'error': 'Select a transformable object or a containing instance'}
    if any(p.IsA(UsdSkel.Root) or p.IsA(UsdSkel.Skeleton) or bool(UsdSkel.BindingAPI(p).GetInheritedSkeleton()) for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())):
        return {'error': 'Instancer supports static objects; skeletal subtrees cannot be instanced'}
    origin = UsdGeom.XformCache(Usd.TimeCode(float(frame))).GetLocalToWorldTransform(prim).ExtractTranslation()
    return {'sourcePrim': str(prim.GetPath()), 'origin': list(origin)}
