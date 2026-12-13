"""Sparse, branch-local overrides for composed USD camera prims."""
_POSITIVE = ('focalLength', 'horizontalAperture', 'verticalAperture')
_NONNEGATIVE = ('fStop', 'focusDistance')
_SIGNED = ('horizontalApertureOffset', 'verticalApertureOffset')
_FIELDS = ('projection', *_POSITIVE, *_NONNEGATIVE, *_SIGNED, 'clippingRange')
_FLOAT_MAX = 3.4028234663852886e38


def inspect_stage_cameras(request):
    import usd_graph
    from pxr import Usd, UsdGeom

    frame = float(request.get('frame', 0))
    previous = getattr(usd_graph, '_SKIP_SIMULATION', False)
    usd_graph._SKIP_SIMULATION = True
    try:
        stage, keepalive, _ = usd_graph.compile_graph(
            request['graph'], reload=bool(request.get('reload')), frame=frame,
        )
        cameras = []
        transforms = UsdGeom.XformCache(Usd.TimeCode(frame))
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Camera):
                continue
            settings = {}
            for field in _FIELDS:
                value = prim.GetAttribute(field).Get(Usd.TimeCode(frame))
                if field == 'clippingRange' and value is not None:
                    value = list(value)
                if _valid_setting(field, value):
                    settings[field] = value
            cameras.append({
                'path': str(prim.GetPath()),
                'instanceProxy': prim.IsInstanceProxy(),
                'settings': settings,
                'worldTransform': usd_graph.decompose_camera_transform(transforms.GetLocalToWorldTransform(prim)),
                'backdropReference': bool(prim.GetCustomDataByKey('sublayer:backdropReference')),
            })
        return {'cameras': cameras}
    finally:
        usd_graph._SKIP_SIMULATION = previous


def _number(value):
    return type(value) in (float, int) and -_FLOAT_MAX <= value <= _FLOAT_MAX


def _valid_setting(field, value):
    if field == 'projection':
        return value in ('perspective', 'orthographic')
    if field == 'clippingRange':
        return (isinstance(value, list) and len(value) == 2 and all(_number(v) for v in value)
                and 0 <= value[0] < value[1])
    if not _number(value):
        return False
    if field in _POSITIVE:
        return value > 0
    if field in _NONNEGATIVE:
        return value >= 0
    return field in _SIGNED


def apply_camera_overrides(stage, overrides):
    from pxr import Gf, Sdf, UsdGeom
    from usd_graph import editable_instance_path

    if not isinstance(overrides, dict) or len(overrides) > 1000:
        raise ValueError('Invalid scene camera overrides')

    for raw_path, values in overrides.items():
        if (not isinstance(raw_path, str) or len(raw_path) > 4096
                or not Sdf.Path.IsValidPathString(raw_path) or not isinstance(values, dict)
                or any(field not in _FIELDS or (value is not None and not _valid_setting(field, value))
                       for field, value in values.items())):
            raise ValueError('Invalid scene camera override')
        path = Sdf.Path(raw_path)
        if not path.IsAbsolutePath() or not path.IsPrimPath() or path.ContainsPrimVariantSelection():
            raise ValueError('Camera override requires an absolute prim path')
        settings = {field: value for field, value in values.items() if value is not None}
        prim = stage.GetPrimAtPath(path)
        if not settings or not prim or not prim.IsActive() or not prim.IsA(UsdGeom.Camera):
            continue

        # A USD instance proxy cannot carry a local opinion. Only open the
        # containing instance chain in this node's editable layer.
        prim = editable_instance_path(stage, path)

        for field, value in settings.items():
            attr = prim.GetAttribute(field)
            if field == 'clippingRange':
                value = Gf.Vec2f(*value)
            attr.Set(value)
