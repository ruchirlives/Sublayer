"""GlobalSkin node: links Blender GlobalSkin plugin textures in place into MaterialX + UsdPreviewSurface."""
from __future__ import annotations

import fnmatch
import hashlib
import os
import tempfile
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

# Small LRU cache of decoded GlobalSkin source textures (uint8 numpy arrays)
# keyed by (abs_path, mtime_ns, size, mode) so dragging layer sliders never
# re-decodes 4K PNGs from disk.
_TEX_ARRAY_CACHE: dict[tuple[str, int, int, str], object] = {}
_TEX_ARRAY_CACHE_MAX = 24
_SRGB_TO_LIN_LUT = None
_LIN_TO_SRGB_LUT = None


def _get_srgb_luts():
    global _SRGB_TO_LIN_LUT, _LIN_TO_SRGB_LUT
    if _SRGB_TO_LIN_LUT is None:
        import numpy as np
        x = np.arange(256, dtype=np.float32) / 255.0
        _SRGB_TO_LIN_LUT = np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)
        lin = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
        srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055)
        _LIN_TO_SRGB_LUT = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    return _SRGB_TO_LIN_LUT, _LIN_TO_SRGB_LUT


def _load_tex_array(path: str, mode: str, target_size: tuple[int, int] | None = None):
    import numpy as np
    from PIL import Image

    st = os.stat(path)
    key = (os.path.normcase(os.path.abspath(path)), st.st_mtime_ns, st.st_size, mode)
    arr = _TEX_ARRAY_CACHE.get(key)
    if arr is None:
        with Image.open(path) as im:
            im_conv = im.convert(mode)
            arr = np.asarray(im_conv, dtype=np.uint8).copy()
        if len(_TEX_ARRAY_CACHE) >= _TEX_ARRAY_CACHE_MAX:
            _TEX_ARRAY_CACHE.pop(next(iter(_TEX_ARRAY_CACHE)))
        _TEX_ARRAY_CACHE[key] = arr
    if target_size is not None and (arr.shape[1], arr.shape[0]) != target_size:
        with Image.fromarray(arr, mode=mode) as im:
            arr = np.asarray(im.resize(target_size, Image.Resampling.BILINEAR), dtype=np.uint8)
    return arr


def _composite_globalskin_base_color(
    base_tex: str | None,
    skin_tint: list[float] | tuple[float, ...],
    ao_path: str | None,
    ao_strength: float,
    layers: list[tuple[str, tuple[float, float, float], float]],
) -> str | None:
    """Composite static GlobalSkin base-color layers (skin tint, AO, freckles, acne,
    blemishes, veins, vitiligo) into a cached PNG so RTX compiles a small, fixed-topology
    MaterialX shader graph instead of 40+ chained nodes.

    Returns the cached PNG path, or `base_tex` unchanged when no layers are active or
    if an image cannot be decoded (e.g. lightweight unit test stubs).
    """
    tint = (float(skin_tint[0]), float(skin_tint[1]), float(skin_tint[2]))
    has_tint = any(abs(c - 1.0) > 1e-4 for c in tint)
    has_ao = bool(ao_path and ao_strength > 0.0)
    active_layers = [(p, col, s, mult) for (p, col, s, mult) in layers if p and s > 0.0]
    if not base_tex or (not has_tint and not has_ao and not active_layers):
        return base_tex

    h = hashlib.sha256()
    h.update(b'gs_comp_v1:')
    try:
        bst = os.stat(base_tex)
        h.update(f'base|{os.path.normcase(os.path.abspath(base_tex))}|{bst.st_mtime_ns}|{bst.st_size};'.encode('utf-8'))
        h.update(f'tint|{tint[0]:.4f},{tint[1]:.4f},{tint[2]:.4f};'.encode('utf-8'))
        if has_ao:
            ast = os.stat(ao_path)
            h.update(f'ao|{os.path.normcase(os.path.abspath(ao_path))}|{ast.st_mtime_ns}|{ast.st_size}|{ao_strength:.4f};'.encode('utf-8'))
        for lp, col, s, mult in active_layers:
            lst = os.stat(lp)
            h.update(
                f'layer|{os.path.normcase(os.path.abspath(lp))}|{lst.st_mtime_ns}|{lst.st_size}|'
                f'{col[0]:.4f},{col[1]:.4f},{col[2]:.4f}|{s:.4f}|{1 if mult else 0};'.encode('utf-8')
            )
    except OSError:
        return base_tex

    cache_dir = os.path.join(tempfile.gettempdir(), 'sublayer_globalskin_cache')
    out_fp = os.path.join(cache_dir, f'gs_{h.hexdigest()[:24]}.jpg')
    if os.path.isfile(out_fp) and os.path.getsize(out_fp) > 0:
        try:
            os.utime(out_fp, None)
        except OSError:
            pass
        return out_fp

    try:
        import numpy as np
        from PIL import Image

        srgb_to_lin, lin_to_srgb = _get_srgb_luts()
        base_u8 = _load_tex_array(base_tex, 'RGB')
        h_px, w_px = base_u8.shape[0], base_u8.shape[1]
        color = srgb_to_lin[base_u8].copy()  # (H, W, 3) linear float32

        if has_tint:
            color *= np.array(tint, dtype=np.float32)

        if has_ao:
            ao_u8 = _load_tex_array(ao_path, 'RGB', (w_px, h_px))
            # Match MaterialX: AO is read as 'raw' (linear 0..1), mixed by ao_strength
            ao_f = ao_u8.astype(np.float32) * (1.0 / 255.0)
            color *= (1.0 - float(ao_strength)) + float(ao_strength) * ao_f

        for lp, col, s, mult in active_layers:
            mask_u8 = _load_tex_array(lp, 'L', (w_px, h_px))
            amt = np.clip(mask_u8.astype(np.float32) * (float(s) / 255.0), 0.0, 1.0)[..., None]
            fg = np.array(col, dtype=np.float32)
            if mult:
                color *= (1.0 - amt) + amt * fg
            else:
                color = color * (1.0 - amt) + fg * amt

        idx = np.clip(np.rint(np.clip(color, 0.0, 1.0) * 4095.0), 0, 4095).astype(np.int32)
        out_u8 = lin_to_srgb[idx]

        os.makedirs(cache_dir, exist_ok=True)
        tmp_fp = f'{out_fp}.{os.getpid()}.tmp.jpg'
        Image.fromarray(out_u8, mode='RGB').save(tmp_fp, format='JPEG', quality=96, subsampling=0)
        os.replace(tmp_fp, out_fp)
        return out_fp
    except Exception:
        return base_tex


def resolve_globalskin_textures_dir(plugin_folder: str) -> str | None:
    """Resolve the textures/ directory from a GlobalSkin plugin folder (never copies files)."""
    raw = str(plugin_folder or '').strip()
    if not raw:
        return None
    p = Path(raw)
    if not p.exists() or not p.is_dir():
        return None
    tex_sub = p / 'textures'
    if tex_sub.is_dir():
        return os.path.abspath(str(tex_sub))
    # Allow pointing directly at the textures directory itself
    if any((p / probe).is_file() for probe in ('Head_ColorBaseMH 01.png', 'Body_ColorBaseMH 01.png', 'MicroPore_01_D.png')):
        return os.path.abspath(str(p))
    return None


def _tex(tex_dir: str, filename: str) -> str | None:
    cand = os.path.join(tex_dir, filename)
    return cand if os.path.isfile(cand) else None


def _find_upstream_basecolor_file(prim: Usd.Prim) -> str | None:
    """Inspect a mesh's existing bound material for a base_color/diffuseColor texture path."""
    try:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat or not mat.GetPrim().IsValid():
            return None
        for child in mat.GetPrim().GetChildren():
            if not child.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(child)
            sid = str(sh.GetIdAttr().Get() or '')
            if sid in ('ND_standard_surface_surfaceshader', 'UsdPreviewSurface'):
                inp_name = 'base_color' if sid.startswith('ND_') else 'diffuseColor'
                inp = sh.GetInput(inp_name)
                if inp and inp.HasConnectedSource():
                    src_api, _, _ = inp.GetConnectedSource()
                    src_sh = UsdShade.Shader(src_api.GetPrim())
                    f_in = src_sh.GetInput('file')
                    if f_in and f_in.Get():
                        asset = f_in.Get()
                        resolved = str(getattr(asset, 'resolvedPath', '') or getattr(asset, 'path', '') or '')
                        if resolved and os.path.isfile(resolved):
                            return resolved
    except Exception:
        pass
    return None


def _find_upstream_normal_file(prim: Usd.Prim) -> tuple[str | None, bool]:
    """Inspect a mesh's existing bound material for a tangent normal map texture path and DirectX Y-flip."""
    try:
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not mat or not mat.GetPrim().IsValid():
            return None, False
        children = list(mat.GetPrim().GetChildren())
        flip_y = any(child.GetName().startswith('MtlxFlipNormalY') for child in children)
        for child in children:
            if not child.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(child)
            if child.GetName() in ('MtlxNormalTex', 'PreviewNormal') or 'normal' in child.GetName().lower():
                f_in = sh.GetInput('file')
                if f_in and f_in.Get():
                    asset = f_in.Get()
                    resolved = str(getattr(asset, 'resolvedPath', '') or getattr(asset, 'path', '') or '')
                    if resolved and os.path.isfile(resolved):
                        return resolved, flip_y
    except Exception:
        pass
    return None, False


def makeup_shader_values(cfg):
    """Map editable makeup settings to the existing, unconnected shader inputs."""
    def strength(key, default, scale=1.0):
        return max(0.0, min(1.0, float(cfg.get(key, default)))) * scale

    return {
        'makeupStrength': ('MtlxMakeup_Amt', strength('makeupStrength', 0.0, 0.75)),
        'makeupColor': ('MtlxMakeup_Tint', Gf.Vec3f(*(cfg.get('makeupColor') or [0.55, 0.22, 0.28]))),
        'lipStrength': ('MtlxLips_Amt', strength('lipStrength', 0.0, 0.85)),
        'lipColor': ('MtlxLips_Tint', Gf.Vec3f(*(cfg.get('lipColor') or [0.52, 0.16, 0.18]))),
    }


def makeup_value_updates(stage, node_id, old_cfg, new_cfg):
    """Return property-only opinions for a retained material, or decline if topology changed."""
    import math
    before, after = makeup_shader_values(old_cfg), makeup_shader_values(new_cfg)
    changed = {key for key in old_cfg.keys() | new_cfg.keys() if old_cfg.get(key) != new_cfg.get(key)}
    if not changed or changed - after.keys():
        return None
    scope = stage.GetPrimAtPath(globalskin_material_scope(node_id))
    if not scope:
        return None
    mats = [prim for prim in scope.GetChildren() if prim.IsA(UsdShade.Material) and prim.GetName().startswith('GS_head')]
    updates = {}
    if not mats:
        return None
    for material in mats:
        for key in changed:
            child, value = after[key]
            shader = UsdShade.Shader(stage.GetPrimAtPath(material.GetPath().AppendChild(child)))
            if not shader:
                return None
            attr = shader.GetInput('in2').GetAttr()
            old_value = before[key][1]
            expected_type = Sdf.ValueTypeNames.Float if isinstance(old_value, float) else Sdf.ValueTypeNames.Color3f
            if not attr or attr.GetTypeName() != expected_type or attr.GetConnections() or attr.GetNumTimeSamples():
                return None
            actual = attr.Get()
            if actual is None:
                return None
            same_value = math.isclose(actual, old_value, abs_tol=1e-6) if isinstance(old_value, float) else actual == old_value
            if not same_value:
                return None
            updates[attr.GetPath()] = (attr.GetTypeName(), value)
    return updates


def _author_globalskin_material(
    stage: Usd.Stage,
    mat_path: Sdf.Path,
    tex_dir: str,
    slot: str,
    cfg: dict,
    upstream_basecolor: str | None = None,
    upstream_normal: tuple[str | None, bool] = (None, False),
) -> UsdShade.Material:
    prefix = 'Body' if slot == 'body' else 'Head'
    tone = max(1, min(5, int(cfg.get('skinTone', 1))))
    pore_preset = max(1, min(4, int(cfg.get('porePreset', 1))))
    eyeliner_style = max(0, min(2, int(cfg.get('eyelinerStyle', 0))))

    skin_tint = cfg.get('skinTint') or [1.0, 1.0, 1.0]
    ao_strength = max(0.0, min(1.0, float(cfg.get('aoStrength', 0.35))))
    pore_strength = max(0.0, min(2.0, float(cfg.get('poreStrength', 0.65))))
    micro_pore_strength = max(0.0, min(2.0, float(cfg.get('microPoreStrength', 0.25))))
    micro_pore_scale = max(1.0, min(64.0, float(cfg.get('microPoreScale', 12.0))))
    freckles_strength = max(0.0, min(1.0, float(cfg.get('frecklesStrength', 0.0))))
    acne_strength = max(0.0, min(1.0, float(cfg.get('acneStrength', 0.0))))
    blemish_strength = max(0.0, min(1.0, float(cfg.get('blemishStrength', 0.0))))
    veins_strength = max(0.0, min(1.0, float(cfg.get('veinsStrength', 0.0))))
    vitiligo_strength = max(0.0, min(1.0, float(cfg.get('vitiligoStrength', 0.0))))
    makeup_values = makeup_shader_values(cfg)
    makeup_strength = makeup_values['makeupStrength'][1]
    makeup_color = makeup_values['makeupColor'][1]
    lip_strength = makeup_values['lipStrength'][1]
    lip_color = makeup_values['lipColor'][1]
    eyeliner_strength = max(0.0, min(1.0, float(cfg.get('eyelinerStrength', 0.85))))
    roughness_val = max(0.05, min(1.0, float(cfg.get('roughness', 0.45))))
    specular_val = max(0.0, min(1.0, float(cfg.get('specular', 0.55))))
    specular_ior = max(1.0, min(2.0, float(cfg.get('specularIor', 1.44))))
    coat_val = max(0.0, min(1.0, float(cfg.get('coat', 0.15))))
    coat_roughness = max(0.02, min(1.0, float(cfg.get('coatRoughness', 0.22))))
    sss_val = max(0.0, min(1.0, float(cfg.get('subsurface', 0.45))))
    sss_scale = max(0.0001, min(0.2, float(cfg.get('subsurfaceScale', 0.01))))
    sss_radius = cfg.get('subsurfaceRadius') or [1.0, 0.25, 0.2]

    material = UsdShade.Material.Define(stage, mat_path)
    mtlx = UsdShade.Shader.Define(stage, mat_path.AppendChild('StandardSurface'))
    mtlx.CreateIdAttr('ND_standard_surface_surfaceshader')
    mtlx.CreateInput('base', Sdf.ValueTypeNames.Float).Set(1.0)
    mtlx.CreateInput('specular', Sdf.ValueTypeNames.Float).Set(specular_val)
    mtlx.CreateInput('specular_IOR', Sdf.ValueTypeNames.Float).Set(specular_ior)
    mtlx.CreateInput('metalness', Sdf.ValueTypeNames.Float).Set(0.0)
    if coat_val > 0.0:
        mtlx.CreateInput('coat', Sdf.ValueTypeNames.Float).Set(coat_val)
        mtlx.CreateInput('coat_IOR', Sdf.ValueTypeNames.Float).Set(1.40)
        mtlx.CreateInput('coat_roughness', Sdf.ValueTypeNames.Float).Set(coat_roughness)
    material.CreateSurfaceOutput('mtlx').ConnectToSource(mtlx.CreateOutput('out', Sdf.ValueTypeNames.Token))

    preview = UsdShade.Shader.Define(stage, mat_path.AppendChild('PreviewSurface'))
    preview.CreateIdAttr('UsdPreviewSurface')
    preview.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(specular_ior)
    preview.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    preview.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness_val)
    material.CreateSurfaceOutput().ConnectToSource(preview.CreateOutput('surface', Sdf.ValueTypeNames.Token))

    uv_mtlx = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxUV'))
    uv_mtlx.CreateIdAttr('ND_geompropvalue_vector2')
    uv_mtlx.CreateInput('geomprop', Sdf.ValueTypeNames.String).Set('st')
    uv_out = uv_mtlx.CreateOutput('out', Sdf.ValueTypeNames.Float2)

    uv_prev = UsdShade.Shader.Define(stage, mat_path.AppendChild('PreviewUV'))
    uv_prev.CreateIdAttr('UsdPrimvarReader_float2')
    uv_prev.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    uv_prev_out = uv_prev.CreateOutput('result', Sdf.ValueTypeNames.Float2)

    def _img_color3(name: str, path: str, cs: str = 'srgb_texture', tc=uv_out):
        sh = UsdShade.Shader.Define(stage, mat_path.AppendChild(name))
        sh.CreateIdAttr('ND_image_color3')
        fin = sh.CreateInput('file', Sdf.ValueTypeNames.Asset)
        fin.Set(Sdf.AssetPath(path))
        fin.GetAttr().SetColorSpace(cs)
        sh.CreateInput('texcoord', Sdf.ValueTypeNames.Float2).ConnectToSource(tc)
        return sh.CreateOutput('out', Sdf.ValueTypeNames.Color3f)

    def _img_float(name: str, path: str, cs: str = 'raw', tc=uv_out):
        sh = UsdShade.Shader.Define(stage, mat_path.AppendChild(name))
        sh.CreateIdAttr('ND_image_float')
        fin = sh.CreateInput('file', Sdf.ValueTypeNames.Asset)
        fin.Set(Sdf.AssetPath(path))
        fin.GetAttr().SetColorSpace(cs)
        sh.CreateInput('texcoord', Sdf.ValueTypeNames.Float2).ConnectToSource(tc)
        return sh.CreateOutput('out', Sdf.ValueTypeNames.Float)

    def _mix_color(name: str, bg_out, fg_val_or_out, mask_out, strength: float, *, multiply_tint: bool = False):
        mul = UsdShade.Shader.Define(stage, mat_path.AppendChild(f'{name}_Amt'))
        mul.CreateIdAttr('ND_multiply_float')
        mul.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(mask_out)
        mul.CreateInput('in2', Sdf.ValueTypeNames.Float).Set(float(strength))
        amt_out = mul.CreateOutput('out', Sdf.ValueTypeNames.Float)

        cl = UsdShade.Shader.Define(stage, mat_path.AppendChild(f'{name}_Clamp'))
        cl.CreateIdAttr('ND_clamp_float')
        cl.CreateInput('in', Sdf.ValueTypeNames.Float).ConnectToSource(amt_out)
        cl.CreateInput('low', Sdf.ValueTypeNames.Float).Set(0.0)
        cl.CreateInput('high', Sdf.ValueTypeNames.Float).Set(1.0)
        cl_out = cl.CreateOutput('out', Sdf.ValueTypeNames.Float)

        if multiply_tint and not isinstance(fg_val_or_out, UsdShade.Output):
            # Algebraically identical: mix(bg, bg * fg, m) == bg * mix((1,1,1), fg, m).
            # Referencing bg_out only ONCE avoids O(2^N) expression-tree blowup when
            # NVIDIA MaterialX->MDL inlines chained makeup + lips + eyeliner layers
            # (which previously caused ~78s cold OptiX compiles on GS_head).
            # Keep {name}_Tint.inputs:in2 as the live color input for fast makeup deltas.
            tint_mul = UsdShade.Shader.Define(stage, mat_path.AppendChild(f'{name}_Tint'))
            tint_mul.CreateIdAttr('ND_multiply_color3')
            tint_mul.CreateInput('in1', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
            tint_mul.CreateInput('in2', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in fg_val_or_out]))

            mx = UsdShade.Shader.Define(stage, mat_path.AppendChild(f'{name}_Mix'))
            mx.CreateIdAttr('ND_mix_color3')
            mx.CreateInput('bg', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
            mx.CreateInput('fg', Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tint_mul.CreateOutput('out', Sdf.ValueTypeNames.Color3f)
            )
            mx.CreateInput('mix', Sdf.ValueTypeNames.Float).ConnectToSource(cl_out)

            apply_mul = UsdShade.Shader.Define(stage, mat_path.AppendChild(f'{name}_Apply'))
            apply_mul.CreateIdAttr('ND_multiply_color3')
            apply_mul.CreateInput('in1', Sdf.ValueTypeNames.Color3f).ConnectToSource(bg_out)
            apply_mul.CreateInput('in2', Sdf.ValueTypeNames.Color3f).ConnectToSource(
                mx.CreateOutput('out', Sdf.ValueTypeNames.Color3f)
            )
            return apply_mul.CreateOutput('out', Sdf.ValueTypeNames.Color3f)

        mx = UsdShade.Shader.Define(stage, mat_path.AppendChild(f'{name}_Mix'))
        mx.CreateIdAttr('ND_mix_color3')
        mx.CreateInput('bg', Sdf.ValueTypeNames.Color3f).ConnectToSource(bg_out)
        fg_in = mx.CreateInput('fg', Sdf.ValueTypeNames.Color3f)
        if isinstance(fg_val_or_out, UsdShade.Output):
            fg_in.ConnectToSource(fg_val_or_out)
        else:
            fg_in.Set(Gf.Vec3f(*[float(c) for c in fg_val_or_out]))
        mx.CreateInput('mix', Sdf.ValueTypeNames.Float).ConnectToSource(cl_out)
        return mx.CreateOutput('out', Sdf.ValueTypeNames.Color3f)

    # 1. Base Skin Color + Tint + AO + Imperfection layers -> composite into a single cached PNG
    # so RTX compiles a compact, fixed-topology MaterialX shader instead of 40+ chained nodes.
    raw_base_tex = upstream_basecolor if (cfg.get('useUpstreamBaseColor') and upstream_basecolor) else _tex(tex_dir, f'{prefix}_ColorBaseMH 0{tone}.png')
    ao_path = _tex(tex_dir, f'{prefix}_AO_MH.png')
    imperfection_layers = []
    if freckles_strength > 0.0:
        imperfection_layers.append((_tex(tex_dir, f'{prefix}_Freckle_MH.png'), (0.28, 0.14, 0.08), freckles_strength * 0.7, False))
    if acne_strength > 0.0:
        imperfection_layers.append((_tex(tex_dir, f'{prefix}_AcneBase_MH.png'), (0.58, 0.16, 0.14), acne_strength * 0.75, False))
    if blemish_strength > 0.0 and slot == 'head':
        imperfection_layers.append((_tex(tex_dir, 'Head_Belmish1_MH.png'), (0.45, 0.22, 0.18), blemish_strength * 0.65, False))
    if veins_strength > 0.0:
        imperfection_layers.append((_tex(tex_dir, f'{prefix}_Veins_MH.png'), (0.18, 0.26, 0.36), veins_strength * 0.5, False))
    if vitiligo_strength > 0.0:
        imperfection_layers.append((_tex(tex_dir, f'{prefix}_vitiligo_MH.png'), (0.90, 0.80, 0.74), vitiligo_strength * 0.85, False))
    # Composite eyeliner into the base color texture as well: chaining a 3rd live
    # ND_mix_color3 layer (Makeup + Lips + Eyeliner) hits a ~50s compile-time cliff
    # in NVIDIA's MaterialX->MDL optimizer, whereas 2 live layers compile in <1s.
    if slot == 'head' and eyeliner_style in (1, 2) and eyeliner_strength > 0.0:
        imperfection_layers.append((_tex(tex_dir, f'MU_Eyeliner0{eyeliner_style}_MH.png'), (0.04, 0.04, 0.045), eyeliner_strength, True))

    base_tex = _composite_globalskin_base_color(
        raw_base_tex,
        skin_tint,
        ao_path,
        ao_strength,
        imperfection_layers,
    )
    if base_tex:
        base_color_out = _img_color3('MtlxBaseColor', base_tex, 'srgb_texture')
        color_out = base_color_out
        prev_tex = UsdShade.Shader.Define(stage, mat_path.AppendChild('PreviewBaseColor'))
        prev_tex.CreateIdAttr('UsdUVTexture')
        prev_tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(base_tex))
        prev_tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
        prev_tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv_prev_out)
        preview.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
            prev_tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        )
    else:
        const_c = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxBaseConst'))
        const_c.CreateIdAttr('ND_constant_color3')
        const_c.CreateInput('value', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.72, 0.56, 0.48))
        base_color_out = const_c.CreateOutput('out', Sdf.ValueTypeNames.Color3f)
        color_out = base_color_out
        preview.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.72, 0.56, 0.48))

    # 4. Head Makeup layers (MU_Makeup_MH.png is RGB-packed: R=Lips, G=Eyeshadow, B=Blush)
    if slot == 'head':
        mu_path = _tex(tex_dir, 'MU_Makeup_MH.png')
        # Keep the makeup network connected at zero weight so sliders change values, not topology.
        mu_rgb_out = _img_color3('MtlxMakeupRGB', mu_path, 'raw') if mu_path else None
        if mu_rgb_out is not None:
            # Extract G (eyeshadow) + B (blush) — NOT R (lips)!
            g_ext = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxMakeup_G'))
            g_ext.CreateIdAttr('ND_extract_color3')
            g_ext.CreateInput('in', Sdf.ValueTypeNames.Color3f).ConnectToSource(mu_rgb_out)
            g_ext.CreateInput('index', Sdf.ValueTypeNames.Int).Set(1)
            b_ext = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxMakeup_B'))
            b_ext.CreateIdAttr('ND_extract_color3')
            b_ext.CreateInput('in', Sdf.ValueTypeNames.Color3f).ConnectToSource(mu_rgb_out)
            b_ext.CreateInput('index', Sdf.ValueTypeNames.Int).Set(2)
            gb_add = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxMakeup_GB'))
            gb_add.CreateIdAttr('ND_add_float')
            gb_add.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(g_ext.CreateOutput('out', Sdf.ValueTypeNames.Float))
            gb_add.CreateInput('in2', Sdf.ValueTypeNames.Float).ConnectToSource(b_ext.CreateOutput('out', Sdf.ValueTypeNames.Float))
            color_out = _mix_color(
                'MtlxMakeup', color_out, makeup_color,
                gb_add.CreateOutput('out', Sdf.ValueTypeNames.Float),
                makeup_strength, multiply_tint=True,
            )
        if mu_rgb_out is not None or _tex(tex_dir, 'MU_Contour_Lips_MH.png'):
            if mu_rgb_out is not None:
                r_ext = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxLips_R'))
                r_ext.CreateIdAttr('ND_extract_color3')
                r_ext.CreateInput('in', Sdf.ValueTypeNames.Color3f).ConnectToSource(mu_rgb_out)
                r_ext.CreateInput('index', Sdf.ValueTypeNames.Int).Set(0)
                color_out = _mix_color(
                    'MtlxLips', color_out, lip_color,
                    r_ext.CreateOutput('out', Sdf.ValueTypeNames.Float),
                    lip_strength, multiply_tint=True,
                )
            else:
                p = _tex(tex_dir, 'MU_Contour_Lips_MH.png')
                if p:
                    color_out = _mix_color('MtlxLips', color_out, lip_color, _img_float('MtlxLipsTex', p), lip_strength, multiply_tint=True)

    mtlx.CreateInput('base_color', Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)

    # 5. Roughness (modulated by Pores map when present)
    pores_path = _tex(tex_dir, f'{prefix}_Pores_MH.png')
    if pores_path:
        pores_out = _img_float('MtlxPoresRough', pores_path, 'raw')
        r_mul = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxRoughVar'))
        r_mul.CreateIdAttr('ND_multiply_float')
        r_mul.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(pores_out)
        r_mul.CreateInput('in2', Sdf.ValueTypeNames.Float).Set(0.18)
        r_add = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxRoughAdd'))
        r_add.CreateIdAttr('ND_add_float')
        r_add.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(r_mul.CreateOutput('out', Sdf.ValueTypeNames.Float))
        r_add.CreateInput('in2', Sdf.ValueTypeNames.Float).Set(max(0.05, roughness_val - 0.09))
        r_cl = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxRoughClamp'))
        r_cl.CreateIdAttr('ND_clamp_float')
        r_cl.CreateInput('in', Sdf.ValueTypeNames.Float).ConnectToSource(r_add.CreateOutput('out', Sdf.ValueTypeNames.Float))
        r_cl.CreateInput('low', Sdf.ValueTypeNames.Float).Set(0.08)
        r_cl.CreateInput('high', Sdf.ValueTypeNames.Float).Set(0.95)
        mtlx.CreateInput('specular_roughness', Sdf.ValueTypeNames.Float).ConnectToSource(r_cl.CreateOutput('out', Sdf.ValueTypeNames.Float))
    else:
        mtlx.CreateInput('specular_roughness', Sdf.ValueTypeNames.Float).Set(roughness_val)

    # 6. Normal + Bump: preserve upstream tangent normal map (e.g. MetaHuman Head_Normal.png)
    # and layer GlobalSkin DP + MicroPore bump on top via ND_bump_vector3.inputs:normal!
    up_nrm_path, up_nrm_flip_y = upstream_normal
    base_normal_out = None
    if up_nrm_path and os.path.isfile(up_nrm_path):
        n_img = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxUpstreamNormalTex'))
        n_img.CreateIdAttr('ND_image_vector3')
        nf = n_img.CreateInput('file', Sdf.ValueTypeNames.Asset)
        nf.Set(Sdf.AssetPath(up_nrm_path))
        nf.GetAttr().SetColorSpace('raw')
        n_img.CreateInput('texcoord', Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        n_out = n_img.CreateOutput('out', Sdf.ValueTypeNames.Float3)
        if up_nrm_flip_y:
            n_mul = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxFlipNormalY_Mul'))
            n_mul.CreateIdAttr('ND_multiply_vector3')
            n_mul.CreateInput('in1', Sdf.ValueTypeNames.Float3).ConnectToSource(n_out)
            n_mul.CreateInput('in2', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(1.0, -1.0, 1.0))
            n_add = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxFlipNormalY_Add'))
            n_add.CreateIdAttr('ND_add_vector3')
            n_add.CreateInput('in1', Sdf.ValueTypeNames.Float3).ConnectToSource(n_mul.CreateOutput('out', Sdf.ValueTypeNames.Float3))
            n_add.CreateInput('in2', Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0.0, 1.0, 0.0))
            n_out = n_add.CreateOutput('out', Sdf.ValueTypeNames.Float3)
        n_map = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxUpstreamNormalMap'))
        n_map.CreateIdAttr('ND_normalmap_float')
        n_map.CreateInput('in', Sdf.ValueTypeNames.Float3).ConnectToSource(n_out)
        n_map.CreateInput('scale', Sdf.ValueTypeNames.Float).Set(1.0)
        base_normal_out = n_map.CreateOutput('out', Sdf.ValueTypeNames.Float3)

    dp_path = _tex(tex_dir, f'DP_{prefix}_0{pore_preset}_MH.png')
    micro_path = _tex(tex_dir, 'MicroPore_01_D.png')
    height_out = None
    if dp_path and pore_strength > 0.0:
        dp_tex = _img_float('MtlxDetailPoreTex', dp_path, 'raw')
        dp_mul = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxDetailPoreScale'))
        dp_mul.CreateIdAttr('ND_multiply_float')
        dp_mul.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(dp_tex)
        dp_mul.CreateInput('in2', Sdf.ValueTypeNames.Float).Set(pore_strength * 0.015)
        height_out = dp_mul.CreateOutput('out', Sdf.ValueTypeNames.Float)
    if micro_path and micro_pore_strength > 0.0:
        uv_tile = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxMicroPoreUV'))
        uv_tile.CreateIdAttr('ND_multiply_vector2FA')
        uv_tile.CreateInput('in1', Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        uv_tile.CreateInput('in2', Sdf.ValueTypeNames.Float).Set(micro_pore_scale)
        mp_tex = _img_float('MtlxMicroPoreTex', micro_path, 'raw', tc=uv_tile.CreateOutput('out', Sdf.ValueTypeNames.Float2))
        mp_mul = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxMicroPoreScale'))
        mp_mul.CreateIdAttr('ND_multiply_float')
        mp_mul.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(mp_tex)
        mp_mul.CreateInput('in2', Sdf.ValueTypeNames.Float).Set(micro_pore_strength * 0.008)
        mp_out = mp_mul.CreateOutput('out', Sdf.ValueTypeNames.Float)
        if height_out is not None:
            h_add = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxBumpSum'))
            h_add.CreateIdAttr('ND_add_float')
            h_add.CreateInput('in1', Sdf.ValueTypeNames.Float).ConnectToSource(height_out)
            h_add.CreateInput('in2', Sdf.ValueTypeNames.Float).ConnectToSource(mp_out)
            height_out = h_add.CreateOutput('out', Sdf.ValueTypeNames.Float)
        else:
            height_out = mp_out
    if height_out is not None:
        bump = UsdShade.Shader.Define(stage, mat_path.AppendChild('MtlxBump'))
        bump.CreateIdAttr('ND_bump_vector3')
        bump.CreateInput('height', Sdf.ValueTypeNames.Float).ConnectToSource(height_out)
        bump.CreateInput('scale', Sdf.ValueTypeNames.Float).Set(1.0)
        if base_normal_out is not None:
            bump.CreateInput('normal', Sdf.ValueTypeNames.Float3).ConnectToSource(base_normal_out)
        mtlx.CreateInput('normal', Sdf.ValueTypeNames.Float3).ConnectToSource(bump.CreateOutput('out', Sdf.ValueTypeNames.Float3))
    elif base_normal_out is not None:
        mtlx.CreateInput('normal', Sdf.ValueTypeNames.Float3).ConnectToSource(base_normal_out)

    # 7. Subsurface Scattering (feed underlying composited skin base, not the makeup DAG)
    if sss_val > 0.0:
        mtlx.CreateInput('subsurface', Sdf.ValueTypeNames.Float).Set(sss_val)
        mtlx.CreateInput('subsurface_color', Sdf.ValueTypeNames.Color3f).ConnectToSource(base_color_out)
        mtlx.CreateInput('subsurface_radius', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in sss_radius]))
        mtlx.CreateInput('subsurface_scale', Sdf.ValueTypeNames.Float).Set(sss_scale)

    return material


def globalskin_material_scope(node_id: str) -> Sdf.Path:
    scope_tag = hashlib.sha256(str(node_id).encode('utf-8')).hexdigest()[:8]
    return Sdf.Path(f'/Scene/_GlobalSkin_{scope_tag}')


def _target_terms(query):
    return [term.strip() for term in str(query or '').split(',') if term.strip()]


def _matches_target(prim, terms):
    path = str(prim.GetPath())
    low_path, low_name = path.lower(), prim.GetName().lower()
    for term in terms:
        if any(c in term for c in '*?['):
            if fnmatch.fnmatchcase(low_path, term.lower()) or fnmatch.fnmatchcase(low_name, term.lower()):
                return True
        elif term.startswith('/'):
            # Picker references are exact, case-sensitive USD paths.
            if path == term:
                return True
        elif term.lower() in low_path or term.lower() in low_name:
            return True
    return False


def globalskin_targets(stage: Usd.Stage, cfg: dict):
    """Resolve the same skin targets for authoring and inspector feedback."""
    from metahuman import _classify_mesh_slot

    slot_mode = str(cfg.get('slot') or 'auto').strip().lower()
    terms = _target_terms(cfg.get('targetQuery'))
    explicit = {slot: _target_terms(cfg.get(f'{slot}TargetQuery'))
                for slot in ('head', 'body') if slot_mode in ('auto', slot)}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        assigned = [slot for slot, picks in explicit.items() if _matches_target(prim, picks)]
        if len(assigned) > 1:
            raise ValueError(f'GlobalSkin mesh {prim.GetPath()} is selected for both Head and Body. Remove it from one selection.')
        if assigned:
            yield prim, assigned[0]
            continue
        if terms and not _matches_target(prim, terms):
            continue
        name = prim.GetName().lower()
        path = str(prim.GetPath()).lower()
        detected = _classify_mesh_slot(name, path)
        if detected not in ('head', 'body'):
            continue
        # MetaHuman defaults unknown meshes to head; automatic selection requires skin evidence.
        known = any(token in name for token in ('head', 'face', 'body'))
        if not known and (not terms or slot_mode == 'auto'):
            continue
        if known and slot_mode != 'auto' and detected != slot_mode:
            continue
        target_slot = detected if slot_mode == 'auto' else slot_mode
        if explicit.get(target_slot):
            continue
        yield prim, target_slot


def apply_globalskin(stage: Usd.Stage, cfg: dict | None, node_id: str = 'globalskin') -> int:
    """Author and bind GlobalSkin MaterialX shaders on matched skin meshes in the current anonymous layer."""
    if not isinstance(cfg, dict):
        return 0
    tex_dir = resolve_globalskin_textures_dir(cfg.get('pluginFolder', ''))
    if not tex_dir:
        return 0

    mat_scope = globalskin_material_scope(node_id)
    built_mats = {}
    bound_count = 0
    for prim, target_slot in list(globalskin_targets(stage, cfg)):
        if prim.IsInstanceProxy():
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        upstream_material, _ = binding.ComputeBoundMaterial()
        skin_subsets = []
        if upstream_material:
            for subset in binding.GetMaterialBindSubsets():
                subset_binding = UsdShade.MaterialBindingAPI(subset.GetPrim())
                original_material = subset_binding.GetDirectBinding().GetMaterial()
                if not original_material:
                    original_material, _ = subset_binding.ComputeBoundMaterial()
                if original_material and original_material.GetPath() == upstream_material.GetPath():
                    skin_subsets.append(subset.GetPrim())
        if not built_mats:
            UsdGeom.Scope.Define(stage, mat_scope)
        up_bc = _find_upstream_basecolor_file(prim) if cfg.get('useUpstreamBaseColor') else None
        up_nrm = _find_upstream_normal_file(prim)
        mat_key = (target_slot, up_bc, up_nrm)
        mat = built_mats.get(mat_key)
        if mat is None:
            suffix = f'_{len(built_mats)}' if (up_bc or up_nrm[0]) else ''
            mat_path = mat_scope.AppendChild(f'GS_{target_slot}{suffix}')
            mat = _author_globalskin_material(
                stage, mat_path, tex_dir, target_slot, cfg,
                upstream_basecolor=up_bc, upstream_normal=up_nrm,
            )
            built_mats[mat_key] = mat

        # A mesh can include separately bound eyes, teeth and other non-skin
        # regions. Replace its skin binding and explicitly update only subsets
        # that shared the original skin material.
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants)
        for subset_prim in skin_subsets:
            UsdShade.MaterialBindingAPI.Apply(subset_prim).Bind(mat, bindingStrength=UsdShade.Tokens.weakerThanDescendants)
        bound_count += 1

    return bound_count
