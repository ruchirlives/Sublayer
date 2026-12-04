"""Shared read-only diagnostics and private selective material fallbacks."""
import os


def iter_scene_and_prototype_prims(stage):
    """Yield non-instance-proxy prims on the stage plus each prototype's prims once."""
    from pxr import Usd
    for prim in stage.Traverse():
        yield prim
    for proto in stage.GetPrototypes():
        for prim in Usd.PrimRange(proto):
            yield prim


def _audit_stage_shaders(stage, frame, mdl_search_paths=(), *, referenced_files=None, check_assets=True, check_issues=True):
    """Single-pass audit of shader input assets and Storm-invalid primvar readers."""
    from pathlib import PurePosixPath
    from pxr import Ar, Sdf, Usd, UsdShade

    tc = Usd.TimeCode(frame)
    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    missing = {}
    issues = []
    materials = [] if check_issues else None
    isfile_cache = {}
    mdl_cache = {}
    udim_cache = {}

    def _is_file(path):
        cached = isfile_cache.get(path)
        if cached is None:
            cached = os.path.isfile(path)
            isfile_cache[path] = cached
        return cached

    def _has_mdl(raw_path):
        cached = mdl_cache.get(raw_path)
        if cached is None:
            module = PurePosixPath(raw_path)
            cached = (
                module.as_posix() == raw_path
                and module.suffix == '.mdl'
                and not module.is_absolute()
                and '..' not in module.parts
                and ':' not in raw_path
                and any((folder / module).is_file() for folder in mdl_search_paths)
            )
            mdl_cache[raw_path] = cached
        return cached

    def _resolve_udim(raw_path, attr):
        stack = attr.GetPropertyStack(tc)
        layer = next((spec.layer for spec in stack if spec.HasInfo('default') or spec.HasInfo('timeSamples')), stage.GetRootLayer())
        key = (raw_path, layer.identifier)
        if key not in udim_cache:
            udim_cache[key] = UsdShade.UdimUtils.ResolveUdimTilePaths(raw_path, layer)
        return udim_cache[key]

    def _scan():
        for prim in iter_scene_and_prototype_prims(stage):
            if materials is not None and prim.IsA(UsdShade.Material):
                materials.append(prim)
                continue
            if not prim.IsA(UsdShade.Shader):
                continue
            if check_issues:
                identifier = UsdShade.Shader(prim).GetIdAttr().Get() or ''
                if identifier.startswith('UsdPrimvarReader_'):
                    attr = prim.GetAttribute('inputs:varname')
                    if attr and not attr.GetConnections():
                        name = attr.Get(tc)
                        if name is None or str(name) in ('', '_'):
                            issues.append({
                                'path': str(attr.GetPath()),
                                'reason': 'UV/primvar reader uses an empty or Storm-invalid name: ' + repr(name),
                            })
            if not check_assets:
                continue
            for attr in prim.GetAttributes():
                attr_name = attr.GetName()
                if not (attr_name.startswith('inputs:') or (attr_name.startswith('info:') and attr_name.endswith('sourceAsset'))):
                    continue
                if attr.GetTypeName() not in asset_types:
                    continue
                value = attr.Get(tc)
                assets = [value] if isinstance(value, Sdf.AssetPath) else value or []
                for asset in assets:
                    raw = asset.path
                    if referenced_files is not None and raw:
                        rpath = asset.resolvedPath or raw
                        if os.path.isabs(rpath):
                            referenced_files.add(rpath)
                    if not raw or asset.resolvedPath or (os.path.isabs(raw) and _is_file(raw)):
                        continue
                    if mdl_search_paths and attr_name == 'info:mdl:sourceAsset' and _has_mdl(raw):
                        continue
                    if UsdShade.UdimUtils.IsUdimIdentifier(raw):
                        tiles = _resolve_udim(raw, attr)
                        if tiles:
                            if referenced_files is not None:
                                referenced_files.update(path for path, _ in tiles if os.path.isabs(path))
                            continue
                    missing.setdefault(raw, []).append(str(attr.GetPath()))

    if check_assets:
        with Ar.ResolverContextBinder(stage.GetPathResolverContext()):
            _scan()
    else:
        _scan()

    if issues and materials:
        connected = set()

        def visit(attr):
            path = str(attr.GetPath())
            if path in connected:
                return
            connected.add(path)
            for target in attr.GetConnections():
                other = stage.GetAttributeAtPath(target)
                if other:
                    visit(other)
            prim = attr.GetPrim()
            if attr.GetName().startswith('outputs:') and prim.IsA(UsdShade.Shader):
                for other in prim.GetAttributes():
                    if other.GetName().startswith('inputs:'):
                        visit(other)

        for prim in materials:
            for output in UsdShade.Material(prim).GetOutputs():
                visit(output.GetAttr())
        issues = [issue for issue in issues if issue['path'] in connected]

    missing_list = [{'path': path, 'usedBy': properties} for path, properties in sorted(missing.items())]
    return missing_list, issues


def audit_stage_shaders(stage, frame, mdl_search_paths=(), *, referenced_files=None):
    """Audit composed shader input assets and Storm-invalid primvar readers in one pass."""
    return _audit_stage_shaders(stage, frame, mdl_search_paths, referenced_files=referenced_files)


def missing_shader_assets(stage, frame, mdl_search_paths=(), *, referenced_files=None):
    """Audit composed shader input assets without changing layers or guessing paths."""
    missing_list, _ = _audit_stage_shaders(
        stage, frame, mdl_search_paths, referenced_files=referenced_files, check_assets=True, check_issues=False
    )
    return missing_list


def invalid_shader_inputs(stage, frame):
    """Known Storm-invalid primvar readers; never guess another UV set."""
    _, issues = _audit_stage_shaders(stage, frame, check_assets=False, check_issues=True)
    return issues


def shader_depends_on(stage, attr, broken, seen):
    from pxr import UsdShade
    path = str(attr.GetPath())
    if path in seen:
        return False
    if path in broken:
        return True
    seen.add(path)
    for connection in attr.GetConnections():
        source = stage.GetAttributeAtPath(connection)
        if source and shader_depends_on(stage, source, broken, seen):
            return True
    prim = attr.GetPrim()
    if attr.GetName().startswith('outputs:') and prim.IsA(UsdShade.Shader):
        return any(
            shader_depends_on(stage, item, broken, seen)
            for item in prim.GetAttributes()
            if item.GetName().startswith('inputs:') or
                (item.GetName().startswith('info:') and item.GetName().endswith('sourceAsset'))
        )
    return False


def preserve_mdl_preview(stage, missing, invalid):
    """Disconnect broken alternate outputs on a private flattened NVIDIA stage."""
    from pxr import Sdf, Usd, UsdShade
    layer = stage.GetRootLayer()
    if not layer.anonymous:
        raise ValueError('MDL preview requires a private flattened stage')
    broken_assets = {path for item in missing for path in item['usedBy']}
    broken = broken_assets | {item['path'] for item in invalid}
    disconnected = {}
    for prim in iter_scene_and_prototype_prims(stage):
        if not prim.IsA(UsdShade.Material):
            continue
        material = UsdShade.Material(prim)
        mdl = material.GetSurfaceOutput('mdl')
        if not mdl or not mdl.HasConnectedSource() or shader_depends_on(stage, mdl.GetAttr(), broken, set()):
            continue
        for output in material.GetOutputs():
            attr = output.GetAttr()
            if shader_depends_on(stage, attr, broken, set()):
                for spec in attr.GetPropertyStack():
                    if spec.layer == layer:
                        disconnected[spec.path] = spec
    for spec in disconnected.values():
        spec.connectionPathList.explicitItems = []
    if disconnected:
        # NVIDIA population can resolve assets even on disconnected shaders.
        # Keep the original diagnostics for fallback selection and the UI.
        blocked = {}
        for path in broken_assets:
            attr = stage.GetAttributeAtPath(path)
            if attr:
                for spec in attr.GetPropertyStack():
                    if spec.layer == layer:
                        blocked[spec.path] = spec
        for spec in blocked.values():
            spec.default = Sdf.ValueBlock()
            for time in layer.ListTimeSamplesForPath(spec.path):
                layer.EraseTimeSample(spec.path, time)


def _author_fallback_material(stage, path, outputs):
    from pxr import Gf, Sdf, Sdr, UsdShade

    material = UsdShade.Material.Define(stage, path)

    def shader_at(name):
        candidate = path.AppendChild(name)
        while stage.GetPrimAtPath(candidate):
            candidate = path.AppendChild(candidate.name + "_")
        return UsdShade.Shader.Define(stage, candidate)

    shader = shader_at("Solid")
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.55))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.7)
    shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(1)
    shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    for name in outputs:
        if name.endswith(':surface'):
            context = name[len('outputs:'):-len(':surface')] if name != 'outputs:surface' else ''
            target, port = shader, 'surface'
            if context == 'mtlx' and Sdr.Registry().GetShaderNodeByIdentifier('ND_standard_surface_surfaceshader'):
                target, port = shader_at("SolidMaterialX"), "out"
                target.CreateIdAttr('ND_standard_surface_surfaceshader')
                target.CreateInput('base_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.55))
                target.CreateInput('specular_roughness', Sdf.ValueTypeNames.Float).Set(.7)
                target.CreateOutput(port, Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput(context).ConnectToSource(target.ConnectableAPI(), port)
        else:
            material.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Token).SetConnections([])


def selective_material_preview(stage,missing,frame,invalid=None,*,sparse=False):
    """Private material-network replacements; preserve geometry, bindings and instances."""
    from pxr import Usd,UsdShade,Sdf,UsdUtils
    broken={prop for item in missing for prop in item['usedBy']}|{item['path'] for item in invalid or []}
    affected=[]
    for prim in iter_scene_and_prototype_prims(stage):
        if prim.IsA(UsdShade.Material) and any(shader_depends_on(stage, output.GetAttr(),broken,set()) for output in UsdShade.Material(prim).GetOutputs()):affected.append(prim)
    if not affected:return stage,[],[]
    if sparse and not any(prim.IsInPrototype() for prim in affected) and not any(
        path.startswith('/__Prototype_') for path in broken
    ):
        # RTX flattens this stage later. Express the changes in a private session
        # so missing assets and output bindings never copy the animated source layers.
        overlay = Sdf.Layer.CreateAnonymous('auto-material-preview-overrides.usda')
        overlay.subLayerPaths = [stage.GetSessionLayer().identifier]
        preview = Usd.Stage.OpenMasked(
            stage.GetRootLayer(), overlay, stage.GetPathResolverContext(), stage.GetPopulationMask(), Usd.Stage.LoadNone,
        )
        if not preview:
            raise ValueError('Unable to compose selective material preview')
        preview.SetLoadRules(stage.GetLoadRules())
        preview.SetInterpolationType(stage.GetInterpolationType())
        preview.SetEditTarget(overlay)
        for prim in affected:
            outputs = [output.GetFullName() for output in UsdShade.Material(prim).GetOutputs()]
            _author_fallback_material(preview, prim.GetPath(), outputs)
        for item in missing:
            for path in item['usedBy']:
                attr = preview.GetAttributeAtPath(path)
                if attr:
                    attr.Block()
        return preview, [stage, overlay, preview], [str(prim.GetPath()) for prim in affected]
    # One replacement template per render context set, not one geometry copy
    # per binding/face/instance. Copy only affected source layers and ancestors,
    # memoizing each layer to retain shared reference/prototype identity.
    layers={l.identifier:l for l in stage.GetUsedLayers()};pending=list(layers.values())
    while pending:
        owner=pending.pop()
        for asset in owner.GetCompositionAssetDependencies():
            if not asset:
                continue
            child=Sdf.Layer.FindOrOpen(Sdf.ComputeAssetPathRelativeToLayer(owner,asset))
            if child and child.identifier not in layers:layers[child.identifier]=child;pending.append(child)
    edits={}
    for prim in affected:
        spec=next((spec for spec in prim.GetPrimStack() if spec.layer.identifier in layers),None)
        if spec is None:raise ValueError('Unable to locate material definition for preview: '+str(prim.GetPath()))
        edits.setdefault(spec.layer.identifier,{})[str(spec.path)]=[a.GetFullName() for a in UsdShade.Material(prim).GetOutputs()]
    parents={}
    for identifier,owner in layers.items():
        for asset in owner.GetCompositionAssetDependencies():
            if not asset:
                continue
            child=Sdf.Layer.Find(Sdf.ComputeAssetPathRelativeToLayer(owner,asset))
            if child:parents.setdefault(child.identifier,set()).add(identifier)
    changed=set(edits);pending=list(changed)
    while pending:
        for parent in parents.get(pending.pop(),[]):
            if parent not in changed:changed.add(parent);pending.append(parent)
    root=stage.GetRootLayer();changed.add(root.identifier)
    clones={key:Sdf.Layer.CreateAnonymous('auto-material-preview.usda') for key in changed}
    keepalive=[]
    for key,clone in clones.items():
        owner=layers[key];clone.TransferContent(owner)
        def anchor(asset):
            if not asset:
                return asset
            anchored=Sdf.ComputeAssetPathRelativeToLayer(owner,asset);child=Sdf.Layer.Find(anchored)
            return clones[child.identifier].identifier if child and child.identifier in clones else anchored
        UsdUtils.ModifyAssetPaths(clone,anchor)
        for path,outputs in edits.get(key,{}).items():
            template=Usd.Stage.CreateInMemory()
            _author_fallback_material(template, Sdf.Path('/Fallback'), outputs)
            Sdf.CopySpec(template.GetRootLayer(),'/Fallback',clone,Sdf.Path(path))
            keepalive.append(template)
    session=stage.GetSessionLayer();session=clones.get(session.identifier,session)
    result=Usd.Stage.Open(clones[root.identifier],session,stage.GetPathResolverContext())
    if result is None:raise ValueError('Unable to compose selective material preview')
    keepalive.extend([*clones.values(),result])
    affected_paths = []
    protos = list(stage.GetPrototypes())
    for p in affected:
        if p.IsInPrototype():
            owner_proto = next((pr for pr in protos if p.GetPath().HasPrefix(pr.GetPath())), None)
            if owner_proto is not None:
                rel = p.GetPath().MakeRelativePath(owner_proto.GetPath())
                for inst in owner_proto.GetInstances():
                    affected_paths.append(str(inst.GetPath().AppendPath(rel)))
                continue
        affected_paths.append(str(p.GetPath()))
    return result,keepalive,affected_paths

