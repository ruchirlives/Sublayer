"""Cache and USD authoring for generated smoke density grids."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def cache_root():
    from usd_graph import _shared_cache_dir
    return Path(_shared_cache_dir('procedural-smoke'))


def cached_density(config):
    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config, sort_keys=True, allow_nan=False)
    script = Path(__file__).with_name('procedural_smoke.py')
    digest = hashlib.sha256(script.read_bytes() + payload.encode()).hexdigest()
    path = root / (digest + '.vdb')
    if path.is_file() and path.stat().st_size > 0:
        return path
    configured = os.environ.get('SUBLAYER_VDB_PYTHON')
    candidates = [Path(configured)] if configured else [
        Path('I:/AI/Sublayer/packages/vdb-writer/env/python.exe'),
        Path(os.environ.get('LOCALAPPDATA') or tempfile.gettempdir()) / 'Sublayer' / 'runtimes' / 'vdb-writer' / 'env' / 'python.exe',
    ]
    python = next((p for p in candidates if p.is_file()), None)
    if python is None:
        raise ValueError('Procedural smoke needs the OpenVDB writer runtime; run scripts/setup-vdb-writer.ps1 or set SUBLAYER_VDB_PYTHON.')
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env['PATH'] = str(python.parent / 'Library' / 'bin') + os.pathsep + str(python.parent) + os.pathsep + env.get('PATH', '')
    fd, temporary = tempfile.mkstemp(suffix='.vdb', dir=root)
    os.close(fd)
    try:
        result = subprocess.run([str(python), str(script), temporary], input=payload, text=True,
                                capture_output=True, env=env, timeout=90, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode or not Path(temporary).stat().st_size:
            raise ValueError('OpenVDB smoke generation failed: ' + result.stderr.strip()[-2000:])
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def add_smoke(stage, node, config, frame=0, secondary=False):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdVol
    root = stage.GetDefaultPrim().GetPath()
    up = str(UsdGeom.GetStageUpAxis(stage)).upper()
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    if config['volumetricAutoBounds']:
        cache = UsdGeom.BBoxCache(Usd.TimeCode(frame), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        bounds = Gf.Range3d()
        for prim in stage.Traverse():
            if prim.GetPath().HasPrefix(Sdf.Path('/Render')) or prim.IsA(UsdVol.Volume):
                continue
            if (prim.IsInstance() or prim.IsA(UsdGeom.Gprim)) and UsdGeom.Imageable(prim).ComputeVisibility(Usd.TimeCode(frame)) != UsdGeom.Tokens.invisible:
                bounds.UnionWith(cache.ComputeWorldBound(prim).ComputeAlignedRange())
        if bounds.IsEmpty():
            raise ValueError('Procedural smoke needs visible geometry or manual volume bounds')
        center = bounds.GetMidpoint()
        dimensions = bounds.GetSize()
        vertical = 2 if up == 'Z' else 1
        height = max(float(max(dimensions)), .01 / units)
        silk = config['volumetricMode'] == 'silk'
        size = [max(float(dimensions[i]) * (3.4 if silk else 2.4), height * (1.2 if silk else .65)) for i in range(3)]
        size[vertical] = max(float(dimensions[vertical]) * (1.45 if silk else 1.2), height * .4)
    else:
        center = Gf.Vec3d(*[v / units for v in config['volumetricCenter']])
        size = [v / units for v in config['volumetricSize']]
    params = dict(size=size, up=up, mode=config['volumetricMode'], count=config['smokeTendrilCount'], filaments=config['smokeFilaments'],
                  resolution=config['smokeResolution'], seed=config['smokeSeed'], swirl=config['smokeSwirl'],
                  thickness=config['smokeThickness'], turbulence=config['smokeTurbulence'], phase=config['volumetricNoisePhase'])
    if config['volumetricMode'] == 'silk':
        params.update(ribbonWidth=config['silkRibbonWidth'], twist=config['silkTwist'], feather=config['silkFeather'], secondary=secondary)
    path = cached_density(params)
    ident = hashlib.sha256(node['id'].encode()).hexdigest()[:20]
    volume_path = root.AppendChild('Smoke_' + ident + ('_Secondary' if secondary else ''))
    if stage.GetPrimAtPath(volume_path):
        raise ValueError(f'Procedural smoke namespace collision: {volume_path}')
    volume = UsdVol.Volume.Define(stage, volume_path)
    root_matrix = UsdGeom.XformCache(Usd.TimeCode(frame)).GetLocalToWorldTransform(stage.GetDefaultPrim())
    world = Gf.Matrix4d(1).SetTranslate(center)
    volume.AddTransformOp().Set(world * root_matrix.GetInverse())
    volume.CreateExtentAttr([Gf.Vec3f(*[-v / 2 for v in size]), Gf.Vec3f(*[v / 2 for v in size])])
    field = UsdVol.OpenVDBAsset.Define(stage, volume_path.AppendChild('density'))
    field.CreateFieldNameAttr('density')
    field.CreateFilePathAttr(Sdf.AssetPath(path.as_posix()))
    volume.CreateFieldRelationship('density', field.GetPath())
    volume.GetPrim().CreateAttribute('sublayer:fog:proceduralVolume', Sdf.ValueTypeNames.Bool).Set(True)
    return volume.GetPrim(), path.as_posix()
