"""Resolve Source replacement rows against the original composed stage."""
import re


def selectable_prim(prim):
    from pxr import UsdGeom
    return prim.IsA(UsdGeom.Xformable) or prim.IsA(UsdGeom.Scope)


def _resolve(stage, selector, candidates):
    from pxr import Sdf
    from usd_graph import _compile_prim_path_query

    if not isinstance(selector, dict) or not isinstance(selector.get('value'), str):
        raise ValueError('Invalid prim selector')
    value = selector['value'].strip()
    mode = selector.get('mode')
    if mode == 'prim':
        if len(value) > 4096 or not Sdf.Path.IsValidPathString(value):
            raise ValueError(f'Invalid prim path: {value}')
        path = Sdf.Path(value)
        if not path.IsAbsolutePath() or not path.IsPrimPath() or path.ContainsPrimVariantSelection():
            raise ValueError(f'Choose an absolute prim path: {value}')
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsActive() and prim != stage.GetDefaultPrim() and selectable_prim(prim):
            return [prim]
        return []
    if mode != 'pattern' or len(value) > 512:
        raise ValueError('Invalid replacement pattern')
    match = _compile_prim_path_query(value)
    return [prim for prim in candidates if match(str(prim.GetPath()) if '/' in value else prim.GetName())]


def _pairs(sources, targets):
    if len(sources) == 1:
        return [(sources[0], target) for target in targets]
    donors = {prim.GetName().casefold(): prim for prim in sources}
    names = {prim.GetName().casefold() for prim in targets}
    if len(donors) != len(sources) or len(names) != len(targets) or names != donors.keys():
        raise ValueError('Multiple sources and targets must match by unique prim name. Use separate rows to pair different names.')
    return [(donors[target.GetName().casefold()], target) for target in targets]


def _source_basis(prim):
    from pxr import Gf, Usd, UsdGeom

    basis = Gf.Matrix4d(1)
    while prim and not prim.IsPseudoRoot():
        transform = UsdGeom.Xformable(prim)
        if transform:
            for op in transform.GetOrderedXformOps():
                if op.GetOpName() == 'xformOp:transform:sourceUnits':
                    basis = basis * op.GetOpTransform(Usd.TimeCode.Default())
            if transform.GetResetXformStack():
                break
        prim = prim.GetParent()
    return basis


def _repair_dependencies(stage, source, destination, replaced, dependencies):
    from pxr import Usd, UsdShade
    from usd_graph import editable_instance_path

    def editable(prim):
        return editable_instance_path(stage, prim.GetPath()) if prim.IsInstanceProxy() else prim

    source_path = source.GetPath()
    destination_path = destination.GetPath()

    def remap(path):
        if path.HasPrefix(source_path):
            return path.ReplacePrefix(source_path, destination_path)
        if any(path.HasPrefix(target) for target in replaced):
            raise ValueError(f'Replacement depends on a prim being replaced: {path}')
        dependencies.add(path.GetPrimPath())
        return path

    # A reference preserves the donor subtree. Repair relationships and
    # connections that crossed its reference boundary.
    for prim in Usd.PrimRange(source, Usd.TraverseInstanceProxies()):
        copied = stage.GetPrimAtPath(prim.GetPath().ReplacePrefix(source_path, destination_path))
        if not copied:
            continue
        for rel in prim.GetRelationships():
            targets = rel.GetTargets()
            if any(not path.HasPrefix(source_path) for path in targets):
                copied = editable(copied)
                copied.CreateRelationship(rel.GetName()).SetTargets([remap(path) for path in targets])
        for attr in prim.GetAttributes():
            connections = attr.GetConnections()
            if any(not path.HasPrefix(source_path) for path in connections):
                copied = editable(copied)
                copied.GetAttribute(attr.GetName()).SetConnections([remap(path) for path in connections])

    # A material inherited outside the subtree is absent from the reference.
    binding = UsdShade.MaterialBindingAPI(source)
    for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.preview, UsdShade.Tokens.full):
        material, rel = binding.ComputeBoundMaterial(purpose)
        if material and rel and not rel.GetPrim().GetPath().HasPrefix(source_path):
            dest_material = UsdShade.Material.Get(stage, remap(material.GetPath()))
            if not dest_material:
                raise ValueError(f'Replacement material is unavailable: {material.GetPath()}')
            dest = stage.GetPrimAtPath(destination_path)
            UsdShade.MaterialBindingAPI.Apply(dest).Bind(dest_material, materialPurpose=purpose)


def _omit_connected_branches(stage, branches, replacements, dependencies):
    from pxr import Usd, UsdGeom
    from usd_graph import editable_instance_path

    # Keep any shader, skeleton or other dependency linked by a replacement,
    # including dependencies referenced by those prims.
    remaining = set(dependencies)
    kept = set(replacements)
    while remaining:
        path = remaining.pop()
        if not any(path.HasPrefix(branch) for branch in branches) or any(path.HasPrefix(root) for root in kept):
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        kept.add(path)
        for dependency in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            remaining.update(target.GetPrimPath() for rel in dependency.GetRelationships() for target in rel.GetTargets())
            remaining.update(target.GetPrimPath() for attr in dependency.GetAttributes() for target in attr.GetConnections())

    carriers = {prefix for path in kept for prefix in path.GetPrefixes()[:-1]}
    default = stage.GetDefaultPrim().GetPath()
    pending = list(branches)
    while pending:
        path = pending.pop()
        if path in kept:
            continue
        prim = editable_instance_path(stage, path)
        if path not in carriers and path != default:
            prim.SetActive(False)
            continue
        if prim.IsInstance():
            prim.SetInstanceable(False)
        if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Camera):
            prim.SetTypeName('Xform')
        pending.extend(child.GetPath() for child in prim.GetChildren())


def replace_source_prims(upstream, rules, suppressed_inputs=()):
    from pxr import Gf, Sdf, Usd, UsdGeom
    from usd_graph import editable_instance_path, inherit_stage_metrics

    if not isinstance(rules, list) or len(rules) > 256:
        raise ValueError('Source replacements support up to 256 rows')
    candidates = None
    assignments = {}
    for index, rule in enumerate(rules, 1):
        if not isinstance(rule, dict):
            raise ValueError(f'Invalid Source replacement row {index}')
        if not rule.get('enabled', True):
            continue
        source, target = rule.get('source'), rule.get('target')
        if not isinstance(source, dict) or not isinstance(target, dict):
            raise ValueError(f'Invalid Source replacement selectors in row {index}')
        if any(not str(selector.get('value') or '').strip() for selector in (source, target)):
            continue
        if candidates is None and any(selector.get('mode') == 'pattern' for selector in (source, target)):
            candidates = [
                prim for prim in upstream.Traverse(Usd.TraverseInstanceProxies())
                if prim != upstream.GetDefaultPrim() and selectable_prim(prim)
            ]
        try:
            sources = _resolve(upstream, source, candidates)
            targets = _resolve(upstream, target, candidates)
            if not sources or not targets:
                raise ValueError(f'No {"source" if not sources else "target"} prim matches')
            for donor, receiver in _pairs(sources, targets):
                target_path = receiver.GetPath()
                if donor.GetPath() == target_path:
                    raise ValueError(f'A prim cannot replace itself: {target_path}')
                if target_path in assignments:
                    raise ValueError(f'Target already has a replacement: {target_path}')
                assignments[target_path] = donor
        except (ValueError, re.error) as error:
            raise ValueError(f'Source replacement row {index}: {error}') from None
    if not assignments and not suppressed_inputs:
        return upstream, []
    if len(assignments) > 1000:
        raise ValueError('Source replacement patterns matched more than 1,000 targets')
    for path in assignments:
        if any(parent in assignments for parent in path.GetPrefixes()[:-1]):
            raise ValueError(f'Source replacement targets overlap: {path}')

    layer = Sdf.Layer.CreateAnonymous('source-replacements.usda')
    layer.subLayerPaths = [upstream.GetRootLayer().identifier]
    stage = Usd.Stage.Open(layer)
    inherit_stage_metrics(stage, upstream)
    stage.SetDefaultPrim(stage.GetPrimAtPath(upstream.GetDefaultPrim().GetPath()))
    dependencies = set()
    replacements = set()
    for path, donor in assignments.items():
        recipient_basis = _source_basis(upstream.GetPrimAtPath(path))
        if recipient_basis.GetDeterminant() == 0:
            raise ValueError(f'Source replacement target has singular input coordinates: {path}')
        correction = _source_basis(donor) * recipient_basis.GetInverse()
        target = editable_instance_path(stage, path)
        if target.IsInstance():
            target.SetInstanceable(False)
        children = target.GetAllChildren()
        # Keep placement at the original path. Put the incoming geometry on
        # a fresh child so weaker geometry attributes cannot leak into it.
        target.SetTypeName('Xform')
        for child in children:
            stage.OverridePrim(child.GetPath()).SetActive(False)
        name = 'Replacement'
        existing_names = {child.GetName() for child in children}
        while name in existing_names:
            name += '_'
        dest_path = path.AppendChild(name)
        destination = stage.OverridePrim(dest_path)
        destination.GetReferences().AddReference(upstream.GetRootLayer().identifier, donor.GetPath())
        if not destination.IsDefined():
            raise ValueError(f'Cannot reference replacement source: {donor.GetPath()}')
        dest_xform = UsdGeom.Xformable(destination)
        if dest_xform:
            dest_xform.SetXformOpOrder([])
        if not Gf.IsClose(correction, Gf.Matrix4d(1), 1e-12):
            if not dest_xform:
                destination.SetTypeName('Xform')
                dest_xform = UsdGeom.Xformable(destination)
            dest_xform.AddTransformOp(opSuffix='replacementUnits').Set(correction)
        _repair_dependencies(stage, donor, destination, assignments, dependencies)
        replacements.add(dest_path)
    if suppressed_inputs:
        _omit_connected_branches(stage, suppressed_inputs, replacements, dependencies)
    return stage, [upstream, layer, stage]
