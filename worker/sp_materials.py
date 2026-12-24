"""Author sparse MaterialX + UsdPreviewSurface layers from Substance Painter manifests."""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

from pxr import Ar, Gf, Sdf, Tf, Usd, UsdGeom, UsdShade


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"M_{cleaned}"
    return Tf.MakeValidIdentifier(cleaned)


def _surface_uv_primvars(surface: UsdShade.Shader) -> set[str]:
    """Find named UV readers connected to one render context's surface."""
    if not surface:
        return set()

    stage = surface.GetPrim().GetStage()
    pending = [item.GetAttr().GetPath() for item in surface.GetInputs()]
    visited: set[Sdf.Path] = set()
    names: set[str] = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        attr = stage.GetAttributeAtPath(path)
        if not attr:
            continue
        connections = attr.GetConnections()
        if connections:
            pending.extend(connections)
            continue
        if not UsdShade.Output.IsOutput(attr):
            continue

        shader = UsdShade.Shader(attr.GetPrim())
        if not shader:
            continue
        reader_input = {
            "ND_geompropvalue_vector2": "geomprop",
            "UsdPrimvarReader_float2": "varname",
        }.get(shader.GetIdAttr().Get())
        if reader_input:
            name_input = shader.GetInput(reader_input)
            if name_input:
                for source in name_input.GetValueProducingAttributes():
                    name = str(source.Get() or "").strip()
                    if name and name != "_":
                        names.add(name)
        else:
            pending.extend(item.GetAttr().GetPath() for item in shader.GetInputs())
    return names


def _material_uv_primvars(material: UsdShade.Material | None) -> tuple[str, str]:
    if not material:
        return "st", "st"

    mtlx, _, _ = material.ComputeSurfaceSource("mtlx")
    preview, _, _ = material.ComputeSurfaceSource()
    mtlx_names = _surface_uv_primvars(mtlx)
    preview_names = _surface_uv_primvars(preview)

    # A material with only one named UV set can share it across render contexts.
    # When a context uses multiple sets, its painted maps have no unique match.
    all_names = mtlx_names | preview_names
    fallback = next(iter(all_names)) if len(all_names) == 1 else "st"
    return (
        next(iter(mtlx_names)) if len(mtlx_names) == 1 else fallback,
        next(iter(preview_names)) if len(preview_names) == 1 else fallback,
    )


def _author_sp_material(
    stage: Usd.Stage,
    mat_path: Sdf.Path,
    channels: dict[str, str],
    uv_primvars: tuple[str, str],
) -> UsdShade.Material:
    """Author a dual-context MaterialX (Standard Surface) + UsdPreviewSurface material."""
    material = UsdShade.Material.Define(stage, mat_path)

    # --- MaterialX Standard Surface ---
    mtlx = UsdShade.Shader.Define(stage, mat_path.AppendChild("StandardSurface"))
    mtlx.CreateIdAttr("ND_standard_surface_surfaceshader")
    mtlx.CreateInput("base", Sdf.ValueTypeNames.Float).Set(1.0)
    mtlx.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(1.0)
    mtlx_out = mtlx.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mtlx").ConnectToSource(mtlx_out)

    uv_mtlx = UsdShade.Shader.Define(stage, mat_path.AppendChild("MtlxUV"))
    uv_mtlx.CreateIdAttr("ND_geompropvalue_vector2")
    uv_mtlx.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(uv_primvars[0])
    uv_mtlx_out = uv_mtlx.CreateOutput("out", Sdf.ValueTypeNames.Float2)

    # --- UsdPreviewSurface fallback ---
    preview = UsdShade.Shader.Define(stage, mat_path.AppendChild("PreviewSurface"))
    preview.CreateIdAttr("UsdPreviewSurface")
    preview_out = preview.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(preview_out)

    uv_prev = UsdShade.Shader.Define(stage, mat_path.AppendChild("PreviewUV"))
    uv_prev.CreateIdAttr("UsdPrimvarReader_float2")
    uv_prev.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(uv_primvars[1])
    uv_prev_out = uv_prev.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def _mtlx_image(child: str, path: str, is_color: bool, colorspace: str) -> UsdShade.Output:
        img = UsdShade.Shader.Define(stage, mat_path.AppendChild(child))
        img.CreateIdAttr("ND_image_color3" if is_color else "ND_image_float")
        file_in = img.CreateInput("file", Sdf.ValueTypeNames.Asset)
        file_in.Set(Sdf.AssetPath(path))
        file_in.GetAttr().SetColorSpace(colorspace)
        img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_mtlx_out)
        return img.CreateOutput("out", Sdf.ValueTypeNames.Color3f if is_color else Sdf.ValueTypeNames.Float)

    def _preview_image(child: str, path: str, colorspace: str) -> UsdShade.Shader:
        tex = UsdShade.Shader.Define(stage, mat_path.AppendChild(child))
        tex.CreateIdAttr("UsdUVTexture")
        file_in = tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
        file_in.Set(Sdf.AssetPath(path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_prev_out)
        return tex

    if channels.get("baseColor"):
        p = channels["baseColor"]
        mtlx.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            _mtlx_image("MtlxBaseColor", p, True, "srgb_texture")
        )
        tex = _preview_image("PreviewBaseColor", p, "sRGB")
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
    else:
        mtlx.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.8, 0.8))
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8, 0.8, 0.8))

    if channels.get("roughness"):
        p = channels["roughness"]
        mtlx.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            _mtlx_image("MtlxRoughness", p, False, "raw")
        )
        tex = _preview_image("PreviewRoughness", p, "raw")
        preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )
    else:
        mtlx.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)

    if channels.get("metallic"):
        p = channels["metallic"]
        mtlx.CreateInput("metalness", Sdf.ValueTypeNames.Float).ConnectToSource(
            _mtlx_image("MtlxMetallic", p, False, "raw")
        )
        tex = _preview_image("PreviewMetallic", p, "raw")
        preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )
    else:
        mtlx.CreateInput("metalness", Sdf.ValueTypeNames.Float).Set(0.0)
        preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

    if channels.get("normal"):
        p = channels["normal"]
        norm_img = UsdShade.Shader.Define(stage, mat_path.AppendChild("MtlxNormalTex"))
        norm_img.CreateIdAttr("ND_image_vector3")
        f_in = norm_img.CreateInput("file", Sdf.ValueTypeNames.Asset)
        f_in.Set(Sdf.AssetPath(p))
        f_in.GetAttr().SetColorSpace("raw")
        norm_img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_mtlx_out)

        norm_map = UsdShade.Shader.Define(stage, mat_path.AppendChild("MtlxNormalMap"))
        norm_map.CreateIdAttr("ND_normalmap")
        norm_map.CreateInput("in", Sdf.ValueTypeNames.Vector3f).ConnectToSource(
            norm_img.CreateOutput("out", Sdf.ValueTypeNames.Vector3f)
        )
        mtlx.CreateInput("normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(
            norm_map.CreateOutput("out", Sdf.ValueTypeNames.Vector3f)
        )

        tex = _preview_image("PreviewNormal", p, "raw")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
        preview.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )

    if channels.get("opacity") and _should_wire_opacity(channels["opacity"]):
        p = channels["opacity"]
        op_img_out = _mtlx_image("MtlxOpacity", p, False, "raw")
        op_c3 = UsdShade.Shader.Define(stage, mat_path.AppendChild("MtlxOpacityColor3"))
        op_c3.CreateIdAttr("ND_convert_float_color3")
        op_c3.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(op_img_out)
        mtlx.CreateInput("opacity", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            op_c3.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
        )
        tex = _preview_image("PreviewOpacity", p, "raw")
        preview.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
        )

    if channels.get("emissive"):
        p = channels["emissive"]
        mtlx.CreateInput("emission", Sdf.ValueTypeNames.Float).Set(1.0)
        mtlx.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            _mtlx_image("MtlxEmissive", p, True, "srgb_texture")
        )
        tex = _preview_image("PreviewEmissive", p, "sRGB")
        preview.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )

    return material


def _should_wire_opacity(path: str) -> bool:
    """Guard against SP exporting an all-black opacity map when no opacity channel was painted."""
    try:
        import glob
        import os

        if "<UDIM>" in path:
            parts = path.split("<UDIM>")
            pattern = "1[0-9][0-9][0-9]".join(glob.escape(part) for part in parts)
            candidates = sorted(p for p in glob.glob(pattern) if os.path.isfile(p))
        else:
            candidates = [path] if os.path.isfile(path) else []

        if not candidates:
            return True

        from PIL import Image

        for candidate in candidates:
            with Image.open(candidate) as im:
                if im.convert("L").getextrema() != (0, 0):
                    return True
        return False
    except Exception:
        return True


def _override_sp_material_textures(
    out_stage: Usd.Stage,
    upstream_mat: UsdShade.Material,
    handoff_root: Sdf.Path,
    channels: dict[str, str],
    uv_primvars: tuple[str, str],
) -> Sdf.Path | None:
    """Author sparse overrides on an existing upstream material, replacing only the painted texture inputs.

    Preserves all other shader inputs (SSS, sheen, specular_IOR, coat, etc.) untouched.
    Returns the overridden material path under `handoff_root`, or None if the upstream material
    cannot be patched in-place (e.g. instance proxy or unsupported surface shader).
    """
    mat_prim = upstream_mat.GetPrim()
    if not mat_prim.IsValid() or mat_prim.IsInstanceProxy():
        return None
    orig_mat_path = mat_prim.GetPath()
    if not orig_mat_path.HasPrefix(Sdf.Path("/Scene")):
        return None

    up_mtlx, _, _ = upstream_mat.ComputeSurfaceSource("mtlx")
    up_prev, _, _ = upstream_mat.ComputeSurfaceSource()

    has_mtlx = (
        up_mtlx
        and up_mtlx.GetPrim().IsValid()
        and not up_mtlx.GetPrim().IsInstanceProxy()
        and up_mtlx.GetPrim().GetPath().HasPrefix(Sdf.Path("/Scene"))
        and (up_mtlx.GetIdAttr().Get() or "") == "ND_standard_surface_surfaceshader"
    )
    has_prev = (
        up_prev
        and up_prev.GetPrim().IsValid()
        and not up_prev.GetPrim().IsInstanceProxy()
        and up_prev.GetPrim().GetPath().HasPrefix(Sdf.Path("/Scene"))
        and (up_prev.GetIdAttr().Get() or "") == "UsdPreviewSurface"
    )
    if not has_mtlx and not has_prev:
        return None

    handoff_mat_path = orig_mat_path.ReplacePrefix(Sdf.Path("/Scene"), handoff_root)
    out_stage.OverridePrim(handoff_mat_path)

    mtlx_over = None
    uv_mtlx_out = None
    if has_mtlx:
        mtlx_path = up_mtlx.GetPrim().GetPath().ReplacePrefix(Sdf.Path("/Scene"), handoff_root)
        mtlx_over = UsdShade.Shader(out_stage.OverridePrim(mtlx_path))
        uv_mtlx = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild("SP_MtlxUV"))
        uv_mtlx.CreateIdAttr("ND_geompropvalue_vector2")
        uv_mtlx.CreateInput("geomprop", Sdf.ValueTypeNames.String).Set(uv_primvars[0])
        uv_mtlx_out = uv_mtlx.CreateOutput("out", Sdf.ValueTypeNames.Float2)

    prev_over = None
    uv_prev_out = None
    if has_prev:
        prev_path = up_prev.GetPrim().GetPath().ReplacePrefix(Sdf.Path("/Scene"), handoff_root)
        prev_over = UsdShade.Shader(out_stage.OverridePrim(prev_path))
        uv_prev = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild("SP_PreviewUV"))
        uv_prev.CreateIdAttr("UsdPrimvarReader_float2")
        uv_prev.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(uv_primvars[1])
        uv_prev_out = uv_prev.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def _mtlx_img(child: str, path: str, is_color: bool, colorspace: str) -> UsdShade.Output:
        img = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild(child))
        img.CreateIdAttr("ND_image_color3" if is_color else "ND_image_float")
        f_in = img.CreateInput("file", Sdf.ValueTypeNames.Asset)
        f_in.Set(Sdf.AssetPath(path))
        f_in.GetAttr().SetColorSpace(colorspace)
        img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_mtlx_out)
        return img.CreateOutput("out", Sdf.ValueTypeNames.Color3f if is_color else Sdf.ValueTypeNames.Float)

    def _prev_img(child: str, path: str, colorspace: str) -> UsdShade.Shader:
        tex = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild(child))
        tex.CreateIdAttr("UsdUVTexture")
        f_in = tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
        f_in.Set(Sdf.AssetPath(path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_prev_out)
        return tex

    if channels.get("baseColor"):
        p = channels["baseColor"]
        if mtlx_over is not None:
            bc_out = _mtlx_img("SP_MtlxBaseColor", p, True, "srgb_texture")
            mtlx_over.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(bc_out)
            # Keep SSS albedo in sync if the upstream skin shader drove subsurface_color from a texture
            sss_col_in = up_mtlx.GetInput("subsurface_color")
            if sss_col_in and sss_col_in.HasConnectedSource():
                mtlx_over.CreateInput("subsurface_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(bc_out)
        if prev_over is not None:
            tex = _prev_img("SP_PreviewBaseColor", p, "sRGB")
            prev_over.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )

    if channels.get("roughness"):
        p = channels["roughness"]
        if mtlx_over is not None:
            mtlx_over.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
                _mtlx_img("SP_MtlxRoughness", p, False, "raw")
            )
        if prev_over is not None:
            tex = _prev_img("SP_PreviewRoughness", p, "raw")
            prev_over.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
                tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            )

    if channels.get("metallic"):
        p = channels["metallic"]
        if mtlx_over is not None:
            mtlx_over.CreateInput("metalness", Sdf.ValueTypeNames.Float).ConnectToSource(
                _mtlx_img("SP_MtlxMetallic", p, False, "raw")
            )
        if prev_over is not None:
            tex = _prev_img("SP_PreviewMetallic", p, "raw")
            prev_over.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(
                tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            )

    if channels.get("normal"):
        p = channels["normal"]
        if mtlx_over is not None:
            norm_img = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild("SP_MtlxNormalTex"))
            norm_img.CreateIdAttr("ND_image_vector3")
            f_in = norm_img.CreateInput("file", Sdf.ValueTypeNames.Asset)
            f_in.Set(Sdf.AssetPath(p))
            f_in.GetAttr().SetColorSpace("raw")
            norm_img.CreateInput("texcoord", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_mtlx_out)

            norm_map = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild("SP_MtlxNormalMap"))
            norm_map.CreateIdAttr("ND_normalmap")
            norm_map.CreateInput("in", Sdf.ValueTypeNames.Vector3f).ConnectToSource(
                norm_img.CreateOutput("out", Sdf.ValueTypeNames.Vector3f)
            )
            mtlx_over.CreateInput("normal", Sdf.ValueTypeNames.Vector3f).ConnectToSource(
                norm_map.CreateOutput("out", Sdf.ValueTypeNames.Vector3f)
            )
        if prev_over is not None:
            tex = _prev_img("SP_PreviewNormal", p, "raw")
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
            prev_over.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )

    if channels.get("opacity") and _should_wire_opacity(channels["opacity"]):
        p = channels["opacity"]
        if mtlx_over is not None:
            op_img_out = _mtlx_img("SP_MtlxOpacity", p, False, "raw")
            op_c3 = UsdShade.Shader.Define(out_stage, handoff_mat_path.AppendChild("SP_MtlxOpacityColor3"))
            op_c3.CreateIdAttr("ND_convert_float_color3")
            op_c3.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(op_img_out)
            mtlx_over.CreateInput("opacity", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                op_c3.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
            )
        if prev_over is not None:
            tex = _prev_img("SP_PreviewOpacity", p, "raw")
            prev_over.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
                tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            )

    if channels.get("emissive"):
        p = channels["emissive"]
        if mtlx_over is not None:
            mtlx_over.CreateInput("emission", Sdf.ValueTypeNames.Float).Set(1.0)
            mtlx_over.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                _mtlx_img("SP_MtlxEmissive", p, True, "srgb_texture")
            )
        if prev_over is not None:
            tex = _prev_img("SP_PreviewEmissive", p, "sRGB")
            prev_over.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            )

    return handoff_mat_path


def build_sp_material_layer(
    upstream_stage: Usd.Stage,
    manifest: dict[str, Any],
    *,
    selection: list[str] | None = None,
    node_id: str | None = None,
) -> dict[str, Any]:
    """Build a sparse anonymous .usda layer applying Substance Painter texture sets to upstream prims."""
    texture_sets = manifest.get("textureSets") or {}
    if not isinstance(texture_sets, dict) or not texture_sets:
        raise ValueError("Substance Painter manifest contains no textureSets.")

    selected_roots = []
    if selection is not None:
        from usd_graph import resolve_handoff_selection

        selected_roots = [Sdf.Path(path) for path in resolve_handoff_selection(upstream_stage, selection)]
        for path in selected_roots:
            prim = upstream_stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive() or prim.IsInstanceProxy():
                raise ValueError(f"Substance Painter handoff target changed: {path}. Create a new handoff before syncing.")

    # Index upstream materials and meshes (supporting instanceable roots like Megascans)
    mat_to_prims: dict[str, list[Sdf.Path]] = {}
    mats_by_name: dict[str, dict[Sdf.Path, UsdShade.Material]] = {}
    mat_path_to_prims: dict[Sdf.Path, set[Sdf.Path]] = {}
    prim_to_mat: dict[Sdf.Path, UsdShade.Material] = {}
    mesh_by_name: dict[str, list[Sdf.Path]] = {}
    all_meshes: list[Sdf.Path] = []
    skipped_proxies: list[str] = []

    def _add_unique(bucket: dict[str, list[Sdf.Path]], key: str, path: Sdf.Path) -> None:
        lst = bucket.setdefault(key, [])
        if path not in lst:
            lst.append(path)

    for prim in upstream_stage.Traverse(Usd.TraverseInstanceProxies()):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
            continue
        target_prim = prim
        if prim.IsInstanceProxy():
            # Bind on the enclosing instance root prim so instancing is preserved
            p = prim
            while p and p.IsInstanceProxy():
                p = p.GetParent()
            if not p or not p.IsValid() or p.IsPseudoRoot():
                skipped_proxies.append(str(prim.GetPath()))
                continue
            target_prim = p
        path = target_prim.GetPath()
        in_scope = not selected_roots or any(path.HasPrefix(root) for root in selected_roots)
        if in_scope and prim.IsA(UsdGeom.Mesh):
            if path not in all_meshes:
                all_meshes.append(path)
            _add_unique(mesh_by_name, prim.GetName().lower(), path)
            _add_unique(mesh_by_name, target_prim.GetName().lower(), path)
        binding_api = UsdShade.MaterialBindingAPI(prim)
        bound_mat, _ = binding_api.ComputeBoundMaterial()
        if bound_mat and bound_mat.GetPrim().IsValid():
            mat_name = bound_mat.GetPrim().GetName().lower()
            mat_path = bound_mat.GetPath()
            # Include consumers outside the handoff when deciding whether patching
            # the original shared material would change another object.
            mat_path_to_prims.setdefault(mat_path, set()).add(path)
            if not in_scope:
                continue
            prim_to_mat.setdefault(path, bound_mat)
            mat_base = re.sub(r"_[0-9a-f]{8,}$", "", mat_name)
            for name in dict.fromkeys((mat_name, mat_base)):
                _add_unique(mat_to_prims, name, path)
                mats_by_name.setdefault(name, {})[mat_path] = bound_mat

    layer = Sdf.Layer.CreateAnonymous("sp_materials.usda")
    layer.customLayerData = {
        "orchflowNamespaceVersion": 2,
        "sublayerSyncId": str(time.time_ns()),
    }
    layer.defaultPrim = "Handoff"
    out_stage = Usd.Stage.Open(layer)
    handoff_root = Sdf.Path("/Handoff")
    looks_root = handoff_root.AppendChild("Looks")
    if node_id:
        suffix = hashlib.sha256(node_id.encode("utf-8")).hexdigest()[:16]
        looks_root = looks_root.AppendChild(f"Painter_{suffix}")
    out_stage.OverridePrim(handoff_root)

    applied: list[dict[str, Any]] = []
    unmatched: list[str] = []
    ambiguous: list[str] = []
    bound_count = 0
    overridden_mats: set[Sdf.Path] = set()

    for ts_name, ts_data in texture_sets.items():
        channels = (ts_data or {}).get("channels") or {}
        if not channels:
            unmatched.append(ts_name)
            continue

        key = ts_name.lower()
        safe_key = _safe_name(ts_name).lower()
        base_key = re.sub(r"_[0-9a-f]{8,}$", "", key)
        names = (key, safe_key, base_key)
        matched_material = next((name for name in names if name in mat_to_prims), None)
        upstream_mat = None
        if matched_material is not None:
            candidates = mats_by_name[matched_material]
            if len(candidates) != 1:
                ambiguous.append(ts_name)
                continue
            upstream_mat = next(iter(candidates.values()))
            targets = mat_to_prims[matched_material]
        else:
            targets = next((mesh_by_name[name] for name in names if name in mesh_by_name), [])
            if len(targets) > 1:
                ambiguous.append(ts_name)
                continue
            if not targets and selected_roots and len(texture_sets) == 1:
                scoped_materials = {material.GetPath() for material in prim_to_mat.values()}
                if len(scoped_materials) <= 1:
                    targets = all_meshes
            upstream_mat = next((prim_to_mat[t] for t in targets if t in prim_to_mat), None)

        if not targets:
            unmatched.append(ts_name)
            continue

        # Prefer patching the existing upstream material in-place only when it isn't shared with
        # prims outside this texture set (otherwise author a dedicated SP material and bind it).
        upstream_mat_path = upstream_mat.GetPrim().GetPath() if upstream_mat is not None else None
        uv_primvars = _material_uv_primvars(upstream_mat)
        can_override_in_place = (
            upstream_mat is not None
            and upstream_mat_path is not None
            and upstream_mat_path not in overridden_mats
            and mat_path_to_prims.get(upstream_mat_path, set()) == set(targets)
        )
        overridden_path = (
            _override_sp_material_textures(out_stage, upstream_mat, handoff_root, channels, uv_primvars)
            if can_override_in_place
            else None
        )

        if overridden_path is not None and upstream_mat_path is not None:
            overridden_mats.add(upstream_mat_path)
            bound_paths = [str(t) for t in targets]
            bound_count += len(bound_paths)
            applied.append({
                "textureSet": ts_name,
                "materialPath": str(overridden_path),
                "channels": sorted(channels.keys()),
                "boundPrims": bound_paths,
                "udim": bool((ts_data or {}).get("udim", False)),
                "mode": "override_textures",
            })
            continue

        out_stage.OverridePrim(looks_root.GetParentPath())
        UsdGeom.Scope.Define(out_stage, looks_root)
        mat_path = looks_root.AppendChild(f"SP_{_safe_name(ts_name)}")
        material = _author_sp_material(out_stage, mat_path, channels, uv_primvars)

        bound_paths = []
        for target_path in targets:
            handoff_target = target_path.ReplacePrefix(Sdf.Path("/Scene"), handoff_root)
            over_prim = out_stage.OverridePrim(handoff_target)
            UsdShade.MaterialBindingAPI.Apply(over_prim).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
            bound_paths.append(str(target_path))
            bound_count += 1

        applied.append({
            "textureSet": ts_name,
            "materialPath": str(mat_path),
            "channels": sorted(channels.keys()),
            "boundPrims": bound_paths,
            "udim": bool((ts_data or {}).get("udim", False)),
            "mode": "new_material",
        })

    if not applied:
        raise ValueError(
            "No Substance Painter texture sets matched uniquely within this node's handoff. "
            "Select the intended objects and create a new handoff, or match the upstream material names. "
            f"Unmatched: {', '.join(unmatched) or 'none'}. Ambiguous: {', '.join(ambiguous) or 'none'}."
        )

    return {
        "layer": layer.ExportToString(),
        "report": {
            "applied": applied,
            "unmatchedTextureSets": unmatched,
            "ambiguousTextureSets": ambiguous,
            "skippedProxies": skipped_proxies,
            "textureSetCount": len(applied),
            "boundPrimCount": bound_count,
        },
    }


def _write_grayscale_png(out_path: str, width: int, height: int, gray_u8: bytes) -> None:
    """Write an 8-bit grayscale PNG using only stdlib struct + zlib."""
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit grayscale
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None)
        start = y * width
        rows.extend(gray_u8[start : start + width])
    idat = zlib.compress(bytes(rows), level=6)
    with open(out_path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", idat))
        f.write(_chunk(b"IEND", b""))


def _unpack_png_channel_pure(src_path: str, channel_index: int, out_path: str) -> bool:
    """Decode an 8-bit or 16-bit RGB/RGBA PNG and write a single channel as 8-bit grayscale PNG."""
    import struct
    import zlib

    with open(src_path, "rb") as f:
        data = f.read()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        cdata = data[pos : pos + length]
        pos += length + 4  # skip CRC
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", cdata)
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break

    if interlace != 0 or bit_depth not in (8, 16) or color_type not in (2, 6):
        return False  # only non-interlaced 8/16-bit RGB (2) and RGBA (6)
    channels = 3 if color_type == 2 else 4
    if channel_index >= channels:
        return False

    raw = zlib.decompress(b"".join(idat_parts))
    bpc = bit_depth // 8
    bpp = channels * bpc
    stride = width * bpp

    import numpy as np

    # Reconstruct scanlines (PNG filters 0..4)
    recon = bytearray(height * stride)
    in_pos = 0
    for y in range(height):
        ftype = raw[in_pos]
        in_pos += 1
        row_start = y * stride
        prev_start = (y - 1) * stride
        if ftype == 0:
            recon[row_start : row_start + stride] = raw[in_pos : in_pos + stride]
        elif ftype == 1:  # Sub
            for i in range(stride):
                left = recon[row_start + i - bpp] if i >= bpp else 0
                recon[row_start + i] = (raw[in_pos + i] + left) & 0xFF
        elif ftype == 2:  # Up
            if y == 0:
                recon[row_start : row_start + stride] = raw[in_pos : in_pos + stride]
            else:
                r_arr = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=in_pos)
                p_arr = np.frombuffer(recon, dtype=np.uint8, count=stride, offset=prev_start)
                recon[row_start : row_start + stride] = ((r_arr.astype(np.uint16) + p_arr) & 0xFF).astype(np.uint8).tobytes()
        elif ftype == 3:  # Average
            for i in range(stride):
                left = recon[row_start + i - bpp] if i >= bpp else 0
                up = recon[prev_start + i] if y > 0 else 0
                recon[row_start + i] = (raw[in_pos + i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = recon[row_start + i - bpp] if i >= bpp else 0
                b = recon[prev_start + i] if y > 0 else 0
                c = recon[prev_start + i - bpp] if (y > 0 and i >= bpp) else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[row_start + i] = (raw[in_pos + i] + pr) & 0xFF
        else:
            return False
        in_pos += stride

    if bit_depth == 8:
        arr = np.frombuffer(recon, dtype=np.uint8).reshape((height, width, channels))
        gray_u8 = np.ascontiguousarray(arr[:, :, channel_index]).tobytes()
    else:
        arr = np.frombuffer(recon, dtype=">u2").reshape((height, width, channels))
        gray_u8 = np.ascontiguousarray((arr[:, :, channel_index] >> 8).astype(np.uint8)).tobytes()

    _write_grayscale_png(out_path, width, height, gray_u8)
    return True


def _unpack_channel_to_grayscale(src_path: str, channel_index: int, channel_name: str) -> str:
    """Extract a single channel (0=R, 1=G, 2=B, 3=A) from a packed map (e.g. SRMF/ORM) to a cached grayscale PNG."""
    import hashlib
    import os
    import tempfile

    try:
        st = os.stat(src_path)
        sig = f"{os.path.abspath(src_path)}|{st.st_mtime_ns}|{st.st_size}|{channel_index}|{channel_name}"
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:10]
        stem = os.path.splitext(os.path.basename(src_path))[0]
        out_dir = os.path.join(tempfile.gettempdir(), "sublayer_sp_pbr")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{stem}_{channel_name}_{digest}.png")
        if os.path.isfile(out_path):
            return os.path.abspath(out_path).replace("\\", "/")

        try:
            from PIL import Image

            with Image.open(src_path) as im:
                if im.mode in ("L", "I", "F", "1") and channel_index == 0:
                    return src_path
                rgba = im.convert("RGBA") if channel_index == 3 else im.convert("RGB")
                bands = rgba.split()
                if 0 <= channel_index < len(bands):
                    bands[channel_index].save(out_path, format="PNG")
                    return os.path.abspath(out_path).replace("\\", "/")
        except ImportError:
            pass

        if _unpack_png_channel_pure(src_path, channel_index, out_path):
            return os.path.abspath(out_path).replace("\\", "/")
    except Exception:
        pass
    return src_path


def _painter_texture_file(path: str) -> str | None:
    """Return a standalone file for Painter, materializing packaged USD assets on demand."""
    import os
    import tempfile
    from pathlib import Path

    if os.path.isfile(path):
        return Path(path).absolute().as_posix()
    if not Ar.IsPackageRelativePath(path):
        return None

    package, _ = Ar.SplitPackageRelativePathOuter(path)
    _, member = Ar.SplitPackageRelativePathInner(path)
    try:
        stat = os.stat(package)
        key = f"{os.path.normcase(os.path.abspath(package))}|{stat.st_mtime_ns}|{stat.st_size}|{path}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        name = Path(member)
        directory = Path(tempfile.gettempdir()) / "sublayer_sp_pbr"
        output = directory / f"{name.stem}_{digest}{name.suffix}"
        if output.is_file():
            return output.as_posix()
        asset = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(path))
        if not asset or not asset.GetSize():
            return None
        directory.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(asset.GetBuffer())
            os.replace(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return output.as_posix()
    except (OSError, Tf.ErrorException):
        return None


def extract_stage_pbr_maps(
    stage: Usd.Stage,
    selection: list[str] | None = None,
) -> dict[str, dict[str, str]]:
    """Extract {materialName: {channel: resolvedTexturePath}} from materials on the stage.

    When `selection` is non-empty, only materials bound to the selected prims (or their
    descendants) are included. Packed multi-channel textures (e.g. UE MetaHuman SRMF)
    referenced through extract/swizzle nodes are unpacked to single-channel grayscale PNGs.
    """
    _EXTRACT_SHADERS = {
        "ND_extract_color4",
        "ND_extract_color3",
        "ND_extract_vector4",
        "ND_extract_vector3",
    }
    _SWIZZLE_INDEX = {"r": 0, "g": 1, "b": 2, "a": 3}

    def _find_file_and_channel(
        shader: UsdShade.Shader,
        source_output_name: str = "",
        extract_idx: int | None = None,
        depth: int = 0,
    ) -> tuple[str, int | None] | None:
        if depth > 6 or not shader or not shader.GetPrim().IsValid():
            return None
        shader_id = shader.GetIdAttr().Get() or ""
        cur_idx = extract_idx
        if cur_idx is None:
            if shader_id in _EXTRACT_SHADERS:
                idx_in = shader.GetInput("index")
                if idx_in and idx_in.Get() is not None:
                    try:
                        cur_idx = int(idx_in.Get())
                    except (TypeError, ValueError):
                        pass
            elif shader_id == "UsdUVTexture" and source_output_name in _SWIZZLE_INDEX:
                cur_idx = _SWIZZLE_INDEX[source_output_name]

        file_in = shader.GetInput("file")
        if file_in:
            val = file_in.Get()
            if val is not None:
                p = getattr(val, "resolvedPath", "") or getattr(val, "path", "")
                texture = _painter_texture_file(p) if p else None
                if texture:
                    return (texture, cur_idx)

        for inp in shader.GetInputs():
            for src in inp.GetConnectedSources()[0]:
                if src.source and src.source.GetPrim().IsA(UsdShade.Shader):
                    found = _find_file_and_channel(
                        UsdShade.Shader(src.source.GetPrim()),
                        source_output_name=str(src.sourceName or ""),
                        extract_idx=cur_idx,
                        depth=depth + 1,
                    )
                    if found:
                        return found
        return None

    # When a selection is active, collect only materials bound to selected prims/descendants
    allowed_materials: set[Sdf.Path] | None = None
    cleaned_selection = [s.rstrip("/") for s in (selection or []) if isinstance(s, str) and s.strip()]
    if cleaned_selection:
        sel_paths = [Sdf.Path(s) for s in cleaned_selection if Sdf.Path.IsValidPathString(s)]
        if sel_paths:
            allowed_materials = set()
            for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
                p_path = prim.GetPath()
                if not any(p_path == sp or p_path.HasPrefix(sp) for sp in sel_paths):
                    continue
                if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset) or prim.IsA(UsdGeom.Gprim)):
                    continue
                bound_mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if bound_mat and bound_mat.GetPrim().IsValid():
                    allowed_materials.add(bound_mat.GetPrim().GetPath())

    channel_inputs = {
        "baseColor": ("base_color", "diffuseColor"),
        "roughness": ("specular_roughness", "roughness"),
        "metallic": ("metalness", "metallic"),
        "normal": ("normal",),
        "opacity": ("opacity",),
        "emissive": ("emission_color", "emissiveColor"),
        "ao": ("occlusion",),
    }
    scalar_channels = {"roughness", "metallic", "opacity", "ao"}

    pbr_maps: dict[str, dict[str, str]] = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        if allowed_materials is not None and prim.GetPath() not in allowed_materials:
            continue
        mat = UsdShade.Material(prim)
        mat_name = prim.GetName()
        channels: dict[str, str] = {}
        for ctx in ("mtlx", ""):
            surf, _, _ = mat.ComputeSurfaceSource(ctx) if ctx else mat.ComputeSurfaceSource()
            if not surf or not surf.GetPrim().IsValid():
                continue
            for channel, input_names in channel_inputs.items():
                if channel in channels:
                    continue
                for inp_name in input_names:
                    inp = surf.GetInput(inp_name)
                    if not inp:
                        continue
                    for src in inp.GetConnectedSources()[0]:
                        if src.source and src.source.GetPrim().IsA(UsdShade.Shader):
                            found = _find_file_and_channel(
                                UsdShade.Shader(src.source.GetPrim()),
                                source_output_name=str(src.sourceName or ""),
                            )
                            if found:
                                tex_path, extract_idx = found
                                if extract_idx is not None and channel in scalar_channels:
                                    tex_path = _unpack_channel_to_grayscale(tex_path, extract_idx, channel)
                                channels[channel] = tex_path
                                break
                    if channel in channels:
                        break
        if channels:
            pbr_maps[mat_name] = channels
    return pbr_maps


def extract_stage_normal_maps(stage: Usd.Stage) -> dict[str, str]:
    """Extract {materialName: resolvedNormalMapPath} from bound materials on the stage."""
    return {
        mat_name: ch["normal"]
        for mat_name, ch in extract_stage_pbr_maps(stage).items()
        if "normal" in ch
    }
