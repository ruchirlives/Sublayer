# SPDX-License-Identifier: GPL-3.0-or-later WITH GPL-3.0-linking-exception
#
# Additional Permission under GNU GPL version 3 section 7:
# As a special exception, the copyright holders of Sublayer give you permission
# to combine and run this file with the external, separately installed NVIDIA
# Omniverse RTX runtime libraries (`ovrtx` and `ovstage`), and to distribute
# Sublayer under GPL-3.0-or-later without including those proprietary libraries
# in the Corresponding Source (see LICENSE-EXCEPTION.md).
"""Standalone NVIDIA Omniverse RTX (ovrtx) worker process.

Runs in an isolated Python environment (.venv-ovrtx) to avoid ABI or symbol
collisions with upstream OpenUSD / Hydra. Communicates with the Rust backend
via the ORCHFLOW: stdio JSON protocol.
"""
import sys
import faulthandler
faulthandler.enable(file=sys.stderr)

import base64
import copy
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
import time
import threading
from pathlib import Path

# Ensure worker folder is in sys.path for local helper imports
_worker_dir = os.path.dirname(os.path.abspath(__file__))
if _worker_dir not in sys.path:
    sys.path.insert(0, _worker_dir)

os.environ.setdefault('ORCHFLOW_SKIP_SDR_CHECK', '1')

try:
    import numpy as np
    import ovrtx
    import ovstage
    from PIL import Image
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdRender, Vt
    import usd_graph
    import fog
    usd_graph._INTERACTIVE_MANUAL_SIM = True
    from material_preview import audit_stage_shaders, missing_shader_assets, invalid_shader_inputs, preserve_mdl_preview, selective_material_preview
    from ovrtx_runtime import discover_ovrtx_runtime
    import ovrtx_material_delta
    from viewport_framer import ViewportFramer
    from viewport_bounds import compute_selection_bounds, isolate_prim_in_stage, apply_viewport_visibility, raycast_prim_hit, raycast_stage_mesh_hit, is_excluded_mesh_pick, transform_gizmo_translation
    from viewport_bounds import is_volume_pick, raycast_through_volume, transform_edit_view
except ImportError as exc:
    sys.stderr.write(f"Ovrtx worker import error: {exc}\n")

_PROTOCOL = "ORCHFLOW:"
_TRACE_PHASES = os.environ.get("ORCHFLOW_OVRTX_DEBUG") == "1"
_viewport = None
_phase = ("waiting for request", time.monotonic(), 60)
_RENDER_MODES = {
    "realtime": "RealTimePathTracing",
    "pathTracing": "PathTracing",
    "pathtracing": "PathTracing",
}
_VIEWPORT_PRODUCTS = ("/Render/RenderProduct_Viewport", "/Render/RenderProduct_ViewportOrtho")


_STDOUT_LOCK = threading.Lock()
_RAW_STDOUT = sys.stdout


class _LockedStdout:
    """Thread-safe stdout proxy so worker responses and Win32 pop-up events never interleave mid-line."""

    def __init__(self, wrapped):
        self._wrapped = wrapped

    @property
    def buffer(self):
        return self._wrapped.buffer

    def write(self, data):
        with _STDOUT_LOCK:
            res = self._wrapped.write(data)
            return res

    def flush(self):
        with _STDOUT_LOCK:
            return self._wrapped.flush()

    def isatty(self):
        return self._wrapped.isatty()

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


def _write_stdout_bytes(payload: bytes):
    with _STDOUT_LOCK:
        _RAW_STDOUT.flush()
        _RAW_STDOUT.buffer.write(payload)
        _RAW_STDOUT.buffer.flush()


def report_status(phase_name, details=None):
    global _phase
    if phase_name.startswith(("Hair GPU sim:", "Hair GPU style:")):
        _phase = (phase_name, time.monotonic(), 180)
    try:
        payload = {"phase": phase_name}
        if details:
            payload["details"] = details
        _write_stdout_bytes(("ORCHFLOW_STATUS:" + json.dumps(payload) + "\n").encode("utf-8"))
    except Exception:
        pass


def _copy_stage_metrics(dst_stage, src_stage):
    """Copy upAxis and metersPerUnit from src_stage so overlay references never default to 0.01 (cm)."""
    if dst_stage is None or src_stage is None:
        return
    try:
        from pxr import UsdGeom as _UsdGeom
        _UsdGeom.SetStageUpAxis(dst_stage, _UsdGeom.GetStageUpAxis(src_stage))
        _UsdGeom.SetStageMetersPerUnit(dst_stage, _UsdGeom.GetStageMetersPerUnit(src_stage))
    except Exception:
        pass


def _emit_popup_input(evt):
    try:
        _write_stdout_bytes(("ORCHFLOW_STATUS:" + json.dumps({"popupInput": evt}) + "\n").encode("utf-8"))
    except Exception:
        pass


_POSTFX_DEFAULTS = {
    "tonemapOperator": "acesApproximation",
    "tonemapColorMode": "sRGBLinear",
    "exposureKey": 0.25,
    "whiteScale": 40.2,
    "maxWhiteLuminance": 10.0,
    "whitepoint": [1.0, 1.0, 1.0],
    "dither": 0.0,
    "irayBurnHighlights": 0.7,
    "irayCrushBlacks": 0.5,
    "iraySaturation": 1.0,
    "gradeEnabled": False,
    "gradeBlackPoint": [0.0, 0.0, 0.0],
    "gradeWhitePoint": [1.0, 1.0, 1.0],
    "gradeLift": [0.0, 0.0, 0.0],
    "gradeGain": [1.0, 1.0, 1.0],
    "gradeMultiply": [1.0, 1.0, 1.0],
    "gradeOffset": [0.0, 0.0, 0.0],
    "gradeGamma": [1.0, 1.0, 1.0],
    "gradeContrast": [1.0, 1.0, 1.0],
    "gradeSaturation": [1.0, 1.0, 1.0],
    "autoExposureEnabled": False,
    "autoExposureWhitePointScale": 10.0,
    "autoExposureAdaptationSpeed": 3.5,
    "autoExposureHistogramFilter": "median",
    "autoExposureMinLuminance": 50.0,
    "autoExposureMaxLuminance": 100000.0,
    "bloomEnabled": False,
    "bloomScale": 1.0,
    "bloomCutoff": 0.0,
    "bloomCutoffFuzziness": 0.5,
    "bloomEnergyConservingBlend": False,
    "bloomFStop": 5.0,
    "bloomFocalLength": 35.0,
    "bloomBlades": 5,
    "bloomApertureCircular": False,
    "bloomApertureRotation": 5.0,
    "bloomAnisoFlareWeight": 0.6,
    "bloomHaloFlareWeight": 0.01,
    "bloomIsotropicFlareWeight": 0.4,
    "chromabEnabled": False,
    "chromabStrengthR": -0.055,
    "chromabStrengthG": -0.075,
    "chromabStrengthB": 0.015,
    "chromabUseLanczos": False,
    "vignetteEnabled": False,
    "vignetteStrength": 0.7,
    "vignetteSize": 107.0,
    "filmGrainEnabled": False,
    "filmGrainAmount": 0.05,
    "filmGrainSize": 1.6,
    "sharpness": 0.5,
}


def _graph_has_lighting_node(g):
    """Return True if the active subgraph leading to targetNodeId contains a Light or HDRI node."""
    if not isinstance(g, dict):
        return False
    tgt = g.get("targetNodeId")
    nmap = {n.get("id"): n for n in (g.get("nodes") or []) if isinstance(n, dict) and n.get("id")}
    if not tgt or tgt not in nmap:
        return False
    inc = {}
    for e in (g.get("edges") or []):
        if isinstance(e, dict) and e.get("target") and e.get("source"):
            inc.setdefault(e["target"], []).append(e["source"])
    seen, stack = set(), [tgt]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        n = nmap.get(nid)
        if not n:
            continue
        op = n.get("operation") or (n.get("data") or {}).get("operation")
        if op in ("light", "hdri"):
            return True
        stack.extend(inc.get(nid, ()))
    return False


def _stage_needs_default_lights(stage, graph):
    """Return True when the active subgraph has no Light/HDRI node and no active scene lights."""
    if _graph_has_lighting_node(graph):
        return False
    if stage is None:
        return True
    has_scene_lights = any(
        ('Light' in prim.GetTypeName() or (hasattr(UsdLux, 'LightAPI') and prim.HasAPI(UsdLux.LightAPI)))
        and not prim.GetPath().HasPrefix(Sdf.Path('/Render/DefaultLights'))
        and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
        for prim in stage.Traverse(Usd.TraverseInstanceProxies())
    )
    return not has_scene_lights


def _author_default_lights(stage, *, volume_only=False):
    """Author or reactivate the default studio lighting rig under /Render/DefaultLights."""
    def_scope = UsdGeom.Scope.Define(stage, '/Render/DefaultLights')
    def_scope.GetPrim().SetActive(True)
    dome = UsdLux.DomeLight.Define(stage, "/Render/DefaultLights/DomeLight")
    if hasattr(UsdLux, 'ShadowAPI'):
        UsdLux.ShadowAPI.Apply(dome.GetPrim()).CreateShadowEnableAttr().Set(True)
    dome.CreateIntensityAttr().Set(60.0 if volume_only else 550.0)
    dome.CreateColorAttr().Set(Gf.Vec3f(0.75, 0.77, 0.80))
    key = UsdLux.DistantLight.Define(stage, "/Render/DefaultLights/KeyLight")
    if hasattr(UsdLux, 'ShadowAPI'):
        UsdLux.ShadowAPI.Apply(key.GetPrim()).CreateShadowEnableAttr().Set(True)
    key.CreateIntensityAttr().Set(1250.0)
    key.CreateAngleAttr().Set(18.0)
    key.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.98, 0.95))
    key_xform = UsdGeom.Xformable(key)
    if not any(op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ for op in key_xform.GetOrderedXformOps()):
        key.AddRotateXYZOp().Set(Gf.Vec3f(-30.0, -35.0, 0.0))
    if not volume_only:
        rim = UsdLux.DistantLight.Define(stage, "/Render/DefaultLights/RimLight")
        if hasattr(UsdLux, 'ShadowAPI'):
            UsdLux.ShadowAPI.Apply(rim.GetPrim()).CreateShadowEnableAttr().Set(True)
        rim.CreateIntensityAttr().Set(400.0)
        rim.CreateAngleAttr().Set(18.0)
        rim.CreateColorAttr().Set(Gf.Vec3f(0.92, 0.95, 1.0))
        rim_xform = UsdGeom.Xformable(rim)
        if not any(op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ for op in rim_xform.GetOrderedXformOps()):
            rim.AddRotateXYZOp().Set(Gf.Vec3f(-25.0, 140.0, 0.0))


def _orient_rtx_dome(prim, up_axis):
    if not prim.IsA(UsdLux.DomeLight) or str(prim.GetPath()).startswith("/Render/"):
        return
    xform = UsdGeom.Xformable(prim)
    ops = xform.GetOrderedXformOps()
    if any(op.GetOpName().endswith((":ovrtxUp", ":ovrtxSpin")) for op in ops):
        return
    simple = all(
        op.GetOpName().endswith(":orientToStageUpAxis") or op.GetOpType() == UsdGeom.XformOp.TypeRotateY
        for op in ops
    )
    if simple:
        spin = 0.0
        for op in ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeRotateY:
                spin = float(op.Get() or 0.0)
        reset_stack = xform.GetResetXformStack()
        xform.SetXformOpOrder([], reset_stack)
        if up_axis == "Y":
            xform.AddRotateXOp(opSuffix="ovrtxUp").Set(-90.0)
        if abs(spin) > 1e-6:
            xform.AddRotateZOp(opSuffix="ovrtxSpin").Set(spin)
    elif up_axis == "Y":
        xform.AddRotateXOp(opSuffix="ovrtxUp").Set(-90.0)


def _orient_rtx_domes(stage, up_axis):
    # Keep renderer-specific transforms in the preview session.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in stage.Traverse():
            _orient_rtx_dome(prim, up_axis)


def resolve_graph_postfx(graph):
    """Return merged PostFX settings for the active subgraph (downstream wins), or None."""
    if not isinstance(graph, dict):
        return None
    target = graph.get("targetNodeId")
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    if not target or not nodes:
        return None
    nmap = {n.get("id"): n for n in nodes if isinstance(n, dict) and n.get("id")}
    inc = {}
    for e in edges:
        if isinstance(e, dict) and e.get("source") and e.get("target"):
            inc.setdefault(e["target"], []).append(e["source"])
    visited = set()
    order = []

    def dfs(nid):
        if nid in visited or nid not in nmap:
            return
        visited.add(nid)
        for src in inc.get(nid, ()):
            dfs(src)
        order.append(nid)

    dfs(target)
    merged = None
    for nid in order:
        n = nmap[nid]
        op = n.get("operation") or (n.get("data") or {}).get("operation")
        if op == "postfx":
            raw = n.get("postFx")
            if raw is None and isinstance(n.get("data"), dict):
                raw = n["data"].get("postFx")
            if merged is None:
                merged = dict(_POSTFX_DEFAULTS)
            if isinstance(raw, dict):
                merged.update(raw)
    return merged


def _postfx_vec3(val, default):
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    return (float(default[0]), float(default[1]), float(default[2]))


def build_postfx_attr_specs(cfg):
    """Return list of (attr_name, kind, value) for omni:rtx:post:* & autoExposure:*."""
    c = dict(_POSTFX_DEFAULTS)
    if isinstance(cfg, dict):
        c.update(cfg)
    cutoff = float(c["bloomCutoff"])
    vignette_on = bool(c["vignetteEnabled"])
    grain_on = bool(c["filmGrainEnabled"])
    return [
        # Tone mapping
        ("omni:rtx:post:tonemap:operator", "token", str(c["tonemapOperator"])),
        ("omni:rtx:post:tonemap:colorMode", "token", str(c["tonemapColorMode"])),
        ("omni:rtx:post:tonemap:exposureKey", "float", float(c["exposureKey"])),
        ("omni:rtx:post:tonemap:whiteScale", "float", float(c["whiteScale"])),
        ("omni:rtx:post:tonemap:maxWhiteLuminance", "float", float(c["maxWhiteLuminance"])),
        ("omni:rtx:post:tonemap:whitepoint", "color3f", _postfx_vec3(c["whitepoint"], (1.0, 1.0, 1.0))),
        ("omni:rtx:post:tonemap:dither", "float", float(c["dither"])),
        ("omni:rtx:post:tonemap:irayReinhard:burnHighlights", "float", float(c["irayBurnHighlights"])),
        ("omni:rtx:post:tonemap:irayReinhard:crushBlacks", "float", float(c["irayCrushBlacks"])),
        ("omni:rtx:post:tonemap:irayReinhard:saturation", "float", float(c["iraySaturation"])),
        # Color grading
        ("omni:rtx:post:grade:enabled", "bool", bool(c["gradeEnabled"])),
        ("omni:rtx:post:grade:blackPoint", "color3f", _postfx_vec3(c["gradeBlackPoint"], (0.0, 0.0, 0.0))),
        ("omni:rtx:post:grade:whitePoint", "color3f", _postfx_vec3(c["gradeWhitePoint"], (1.0, 1.0, 1.0))),
        ("omni:rtx:post:grade:lift", "color3f", _postfx_vec3(c["gradeLift"], (0.0, 0.0, 0.0))),
        ("omni:rtx:post:grade:gain", "color3f", _postfx_vec3(c["gradeGain"], (1.0, 1.0, 1.0))),
        ("omni:rtx:post:grade:multiply", "color3f", _postfx_vec3(c["gradeMultiply"], (1.0, 1.0, 1.0))),
        ("omni:rtx:post:grade:offset", "color3f", _postfx_vec3(c["gradeOffset"], (0.0, 0.0, 0.0))),
        ("omni:rtx:post:grade:gamma", "color3f", _postfx_vec3(c["gradeGamma"], (1.0, 1.0, 1.0))),
        ("omni:rtx:post:grade:contrast", "color3f", _postfx_vec3(c["gradeContrast"], (1.0, 1.0, 1.0))),
        ("omni:rtx:post:grade:saturation", "color3f", _postfx_vec3(c["gradeSaturation"], (1.0, 1.0, 1.0))),
        # Auto exposure
        ("omni:rtx:autoExposure:enabled", "bool", bool(c["autoExposureEnabled"])),
        ("omni:rtx:autoExposure:whitePointScale", "float", float(c["autoExposureWhitePointScale"])),
        ("omni:rtx:autoExposure:adaptationSpeed", "float", float(c["autoExposureAdaptationSpeed"])),
        ("omni:rtx:autoExposure:histogramFilter", "token", str(c["autoExposureHistogramFilter"])),
        ("omni:rtx:autoExposure:histogramClamping:minLuminance", "float", float(c["autoExposureMinLuminance"])),
        ("omni:rtx:autoExposure:histogramClamping:maxLuminance", "float", float(c["autoExposureMaxLuminance"])),
        # Bloom & lens flares
        ("omni:rtx:post:bloom:enabled", "bool", bool(c["bloomEnabled"])),
        ("omni:rtx:post:bloom:scale", "float", float(c["bloomScale"])),
        ("omni:rtx:post:bloom:cutoff", "float3", (cutoff, cutoff, cutoff)),
        ("omni:rtx:post:bloom:cutoffFuzziness", "float", float(c["bloomCutoffFuzziness"])),
        ("omni:rtx:post:bloom:energyConservingBlend", "bool", bool(c["bloomEnergyConservingBlend"])),
        ("omni:rtx:post:bloom:fStop", "float", float(c["bloomFStop"])),
        ("omni:rtx:post:bloom:focalLength", "float", float(c["bloomFocalLength"])),
        ("omni:rtx:post:bloom:aperture:blades", "int", int(c["bloomBlades"])),
        ("omni:rtx:post:bloom:apertureShapeCircular", "bool", bool(c["bloomApertureCircular"])),
        ("omni:rtx:post:bloom:aperture:rotation", "float", float(c["bloomApertureRotation"])),
        ("omni:rtx:post:lensFlares:anisoFlareWeight", "float", float(c["bloomAnisoFlareWeight"])),
        ("omni:rtx:post:lensFlares:haloFlareWeight", "float", float(c["bloomHaloFlareWeight"])),
        ("omni:rtx:post:lensFlares:isotropicFlareWeight", "float", float(c["bloomIsotropicFlareWeight"])),
        # Chromatic aberration
        ("omni:rtx:post:chromab:enabled", "bool", bool(c["chromabEnabled"])),
        ("omni:rtx:post:chromab:strengthR", "float", float(c["chromabStrengthR"])),
        ("omni:rtx:post:chromab:strengthG", "float", float(c["chromabStrengthG"])),
        ("omni:rtx:post:chromab:strengthB", "float", float(c["chromabStrengthB"])),
        ("omni:rtx:post:chromab:useLanczosSampler", "bool", bool(c["chromabUseLanczos"])),
        # Vignette & film grain (tvNoise)
        ("omni:rtx:post:tvNoise:enabled", "bool", bool(vignette_on or grain_on)),
        ("omni:rtx:post:tvNoise:vignetting:enabled", "bool", vignette_on),
        ("omni:rtx:post:tvNoise:vignetting:strength", "float", float(c["vignetteStrength"])),
        ("omni:rtx:post:tvNoise:vignetting:size", "float", float(c["vignetteSize"])),
        ("omni:rtx:post:tvNoise:filmGrain:enabled", "bool", grain_on),
        ("omni:rtx:post:tvNoise:filmGrain:amount", "float", float(c["filmGrainAmount"])),
        ("omni:rtx:post:tvNoise:filmGrain:size", "float", float(c["filmGrainSize"])),
        # Sharpening
        ("omni:rtx:post:aa:sharpness", "float", float(c["sharpness"])),
    ]


def apply_postfx_to_render_product(product_prim, cfg):
    """Author PostFX attributes onto a UsdRender.Product prim."""
    if cfg is None:
        return
    from pxr import Gf, Sdf
    type_map = {
        "token": Sdf.ValueTypeNames.Token,
        "bool": Sdf.ValueTypeNames.Bool,
        "int": Sdf.ValueTypeNames.Int,
        "float": Sdf.ValueTypeNames.Float,
        "float3": Sdf.ValueTypeNames.Float3,
        "color3f": Sdf.ValueTypeNames.Color3f,
    }
    for attr_name, kind, val in build_postfx_attr_specs(cfg):
        sdf_type = type_map[kind]
        if kind in ("float3", "color3f"):
            val = Gf.Vec3f(val[0], val[1], val[2])
        product_prim.CreateAttribute(attr_name, sdf_type, custom=False).Set(val)


def _graph_target_label(graph):
    if not isinstance(graph, dict):
        return None
    target_id = graph.get("targetNodeId")
    if not target_id:
        return None
    for node in graph.get("nodes") or ():
        if isinstance(node, dict) and node.get("id") == target_id:
            data = node.get("data") if isinstance(node.get("data"), dict) else node
            return usd_graph._node_progress_label(data)
    return None


def phase(name, timeout=60, report=True):
    global _phase
    _phase = (name, time.monotonic(), timeout)
    if _TRACE_PHASES:
        print("OVRTX phase: " + name, file=sys.stderr, flush=True)
    if report:
        report_status(f"NVIDIA RTX: {name}")


def request_watchdog(done):
    while not done.wait(1):
        name, started, timeout = _phase
        if time.monotonic() - started > timeout:
            message = f"NVIDIA RTX timed out after {timeout}s while {name}. The next preview request will start a new render worker."
            print(message, file=sys.stderr, flush=True)
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            _write_stdout_bytes((_PROTOCOL + json.dumps({"error": message}) + "\n").encode("utf-8"))
            os._exit(124)


def reuse_presented_image(frame, request):
    image_id = frame.get("viewportImageId")
    if image_id and image_id == request.get("presentedViewportImageId"):
        return {
            **{key: value for key, value in frame.items() if key not in ("_binary_bytes", "image")},
            "reusedViewportImage": True,
        }
    return frame


def _use_generated_normals_for_closed_blender_meshes(layer):
    """Let RTX generate smooth normals for closed, opaque Blender shells."""
    from pxr import UsdShade

    stage = Usd.Stage.Open(layer)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAttribute("userProperties:blender:data_name"):
            continue
        mesh = UsdGeom.Mesh(prim)
        if (mesh.GetDoubleSidedAttr().Get() is not True
                or mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none
                or mesh.GetNormalsInterpolation() != UsdGeom.Tokens.vertex
                or not mesh.GetNormalsAttr().HasAuthoredValueOpinion()
                or mesh.GetNormalsAttr().ValueMightBeTimeVarying()):
            continue

        counts_attr = mesh.GetFaceVertexCountsAttr()
        indices_attr = mesh.GetFaceVertexIndicesAttr()
        if counts_attr.ValueMightBeTimeVarying() or indices_attr.ValueMightBeTimeVarying():
            continue
        counts = np.asarray(counts_attr.Get() or [], dtype=np.int64)
        indices = np.asarray(indices_attr.Get() or [], dtype=np.int64)
        if (counts.ndim != 1 or not counts.size or np.any(counts < 3)
                or indices.ndim != 1 or counts.sum() != indices.size
                or np.any(indices < 0)):
            continue

        # Every edge of a consistently wound closed shell occurs once in each direction.
        ends = np.cumsum(counts) - 1
        successors = np.roll(indices, -1)
        successors[ends] = indices[np.r_[0, ends[:-1] + 1]]
        if np.any(indices == successors):
            continue
        forward = indices < successors
        rising = np.column_stack((indices[forward], successors[forward]))
        falling = np.column_stack((successors[~forward], indices[~forward]))
        if len(rising) != len(falling):
            continue
        rising = rising[np.lexsort((rising[:, 1], rising[:, 0]))]
        falling = falling[np.lexsort((falling[:, 1], falling[:, 0]))]
        if (not np.array_equal(rising, falling)
                or np.any(np.all(rising[1:] == rising[:-1], axis=1))):
            continue

        binding = UsdShade.MaterialBindingAPI(prim)
        targets = [prim, *(subset.GetPrim() for subset in binding.GetMaterialBindSubsets())]
        materials = {
            material.GetPath(): material
            for target in targets
            for purpose in ("", "full", "preview")
            for material, _ in [UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial(purpose)]
            if material
        }
        opaque = True
        for material in materials.values():
            for context in ("", "mtlx"):
                shader, _, _ = material.ComputeSurfaceSource(context)
                if not shader:
                    continue
                if shader.GetIdAttr().Get() not in ("UsdPreviewSurface", "ND_standard_surface_surfaceshader"):
                    opaque = False
                    break
                for name, default in (("opacity", 1.0), ("transmission", 0.0), ("thin_walled", False)):
                    port = shader.GetInput(name)
                    if not port:
                        continue
                    value = port.Get()
                    if isinstance(value, (Gf.Vec3f, Gf.Vec3d, Gf.Vec3h)):
                        value = tuple(value)
                        default = (default,) * len(value)
                    if port.HasConnectedSource() or port.GetAttr().ValueMightBeTimeVarying() or value != default:
                        opaque = False
                        break
                if not opaque:
                    break
            if not opaque:
                break
        if opaque:
            mesh.GetNormalsAttr().Block()


def _use_background_plane_preview_surfaces(layer):
    # RTX renders the textured PreviewSurface correctly, but its MaterialX
    # Standard Surface emission is black for these otherwise unlit plates.
    def visit(path):
        if not path.IsPrimPath():
            return
        prim = layer.GetPrimAtPath(path)
        if prim.typeName != 'Material' or not prim.customData.get('sublayer', {}).get('backgroundPlane'):
            return
        output = layer.GetAttributeAtPath(path.AppendProperty('outputs:mtlx:surface'))
        fallback = layer.GetAttributeAtPath(path.AppendProperty('outputs:surface'))
        if output and fallback and fallback.connectionPathList.GetAppliedItems():
            output.connectionPathList.ClearEditsAndMakeExplicit()

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)


def export_preview_snapshot(stage):
    scratch = os.environ.get("ORCHFLOW_OVRTX_SCRATCH") or os.path.join(tempfile.gettempdir(), "orchflow_ovrtx_scratch")
    path = None
    try:
        os.makedirs(scratch, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="orchflow_ovrtx_", suffix=".usdc", dir=scratch)
        os.close(fd)
        if not stage.Export(path) or os.path.getsize(path) == 0:
            raise OSError("OpenUSD did not write a preview snapshot")
        return path
    except (OSError, Tf.ErrorException) as error:
        if path is not None:
            try:
                os.remove(path)
            except OSError:
                pass
        print(f"NVIDIA preview export failed in {scratch}: {error}", file=sys.stderr, flush=True)
        try:
            free = f" ({shutil.disk_usage(scratch).free / 1024**3:.2f} GiB free)"
        except OSError:
            free = ""
        raise RuntimeError(f"Could not write NVIDIA preview snapshot in {scratch}{free}. Check available space and folder access.") from None


_vram_cache = {"ts": 0.0, "used": None, "total": None}
_nvml_state = {"init": False, "lib": None, "handle": None}


def _init_nvml():
    if _nvml_state["init"]:
        return _nvml_state["lib"], _nvml_state["handle"]
    _nvml_state["init"] = True
    try:
        import ctypes

        class _NvmlMemory(ctypes.Structure):
            _fields_ = [
                ("total", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong),
            ]

        lib = ctypes.WinDLL("nvml.dll") if os.name == "nt" else ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None, None
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
            return None, None
        lib._NvmlMemory = _NvmlMemory
        _nvml_state["lib"] = lib
        _nvml_state["handle"] = handle
    except Exception:
        pass
    return _nvml_state["lib"], _nvml_state["handle"]


def _query_gpu_vram(interactive=False):
    if interactive and _vram_cache["used"] is not None:
        return _vram_cache["used"], _vram_cache["total"]
    now = time.time()
    if now - _vram_cache["ts"] < 2.5:
        return _vram_cache["used"], _vram_cache["total"]
    lib, handle = _init_nvml()
    if lib is not None and handle is not None:
        try:
            import ctypes
            mem = lib._NvmlMemory()
            if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0:
                _vram_cache["used"] = int(mem.used // (1024 * 1024))
                _vram_cache["total"] = int(mem.total // (1024 * 1024))
        except Exception:
            pass
    _vram_cache["ts"] = now
    return _vram_cache["used"], _vram_cache["total"]


class OvrtxViewport:
    def __init__(self):
        self.renderer = None
        self.stage = None
        self.ordinal = 0
        self.last_graph_hash = None
        self.last_static_scene_key = None
        self.render_graphs = {}
        self.render_graph_hashes = {}
        self.graph_stages = []
        self.graph_stats = None
        self.material_diagnostics = []
        self.material_fallbacks = []
        self.material_keepalive = []
        self.camera_fit_key = None
        self.last_camera_key = None
        self._viewport_camera_dirty = False
        self.last_width = 0
        self.last_height = 0
        self.temp_usd_path = None
        self._viewport_resolution_override = None
        self.temp_usd_cache = {}
        self._retained_population = None
        self.last_base_key = None
        self.stage_pool = {}
        self.current_usd_stage = None
        self.last_outline_key = None
        self._outline_cache = None
        self.active_selection = []
        self.last_requested_selection = []
        self._material_users_cache = None
        # Incremental material updates: base_layer is what ovstage currently holds as its
        # stable population; the overlay is the single replaceable material delta reference.
        self.base_layer = None
        self.mx_rule_selections = {}
        self.last_suffix = None
        self.last_graph = None
        self.live_transforms = {}
        self._transform_overlay_layer = None
        self._live_ovstage_xforms = {}
        self.pending_groom_graph = None
        self.pending_groom_frame = None
        self.pending_cache_commit = None
        self.last_brush_upload = None
        self.last_brush_frame = None
        self.prepared_hair_node_id = None
        self.live_groom_modified = False
        from ovstage_sync import OvstageSyncEngine
        self._sync_engine = OvstageSyncEngine()
        self._full_rtx_count = 0
        self._last_full_rtx_reason = None
        self._last_sync_fallback_reason = None
        self._pose_overlay_handle = None
        self._pose_overlay_seq = 0
        self._hair_topo_overlay_handle = None
        self._hair_topo_overlay_path = None
        self._hair_topo_overlay_seq = 0
        self._facial_groom_overlay_handle = None
        self._facial_groom_overlay_path = None
        self._facial_groom_overlay_seq = 0
        self._facial_groom_handles = {}
        self._facial_groom_paths = {}
        self._facial_known_curve_paths = {}
        self._facial_live_curve_names = {}
        self.overlay_path = None
        self._material_inspection_cache = None
        self._pin_mat_overlay_active = False
        self._pre_pin_overlay_path = None
        self._pin_overlay_path = None
        self._cache_mask_overlay_active = False
        self._pre_mask_overlay_path = None
        self._cache_mask_overlay_path = None
        self._last_orbit_pivot_seq = 0
        self._pending_camera_sync = None
        self._last_interactive = False
        self.camera_anchor_translation = None
        self.last_update_kind = "none"
        self._cuda_readback_cache = {}
        self.native_popup = None
        self._native_popup_active = False
        self._pt_stall_count = 0
        self._pt_stall_rebuilt_for = None
        self._ensure_initialized()

    def _ensure_initialized(self):
        if self.renderer is None:
            phase("registering NVIDIA schemas")
            ovrtx.register_schema_paths()
            phase("creating NVIDIA renderer")
            user_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            ds_dir = Path(os.environ.get("ORCHFLOW_OVRTX_DATASTORE_CACHE") or
                          user_data / "Sublayer" / "runtimes" / "ovrtx" / "datastore_cache")
            ds_dir.mkdir(parents=True, exist_ok=True)
            log_dir = Path(os.environ.get("ORCHFLOW_OVRTX_SCRATCH") or ds_dir.parent)
            config = ovrtx.RendererConfig(
                selection_outline_enabled=True,
                selection_outline_width=2,
                datastore_cache=f"local://{ds_dir.resolve().as_posix()}",
                log_file_path=(log_dir / f"ovrtx-{os.getpid()}.log").resolve().as_posix(),
            )
            self.renderer = ovrtx.Renderer(config)
            try:
                self.renderer.set_selection_group_styles({
                    1: ovrtx.SelectionGroupStyle(
                        outline_color=(1.0, 0.55, 0.05, 1.0),
                        fill_color=(1.0, 0.55, 0.05, 0.15),
                    ),
                    2: ovrtx.SelectionGroupStyle(
                        outline_color=(0.15, 0.85, 0.95, 1.0),
                        fill_color=(0.15, 0.85, 0.95, 0.18),
                    ),
                })
            except Exception as e:
                sys.stderr.write(f"Ovrtx selection group style init: {e}\n")
            if self.stage is None:
                phase("creating runtime stage")
                self.stage = ovstage.Stage("orchflow_ovrtx_" + uuid.uuid4().hex)
            phase("attaching runtime stage")
            self.renderer.attach_ovstage(self.stage)
            phase("renderer attached", report=False)

    def _invalidate_stage_pool_entries(self):
        for entry in self.stage_pool.values():
            fp = entry.get("delta_path")
            if fp and fp != self.overlay_path and fp != self.temp_usd_path and os.path.isfile(fp):
                try:
                    os.remove(fp)
                except Exception:
                    pass
        self.stage_pool.clear()

    def _flush_stage_pool(self, *, keep_prepared=False):
        self._invalidate_stage_pool_entries()
        if not keep_prepared:
            self._discard_retained_population()
            for item in self.temp_usd_cache.values():
                if item["path"] != self.temp_usd_path:
                    self._delete_snapshot(item["path"])
            self.temp_usd_cache.clear()
        self.last_graph = None

    def _discard_retained_population(self, path=None):
        retained = getattr(self, "_retained_population", None)
        if retained is not None and (path is None or retained[0] == path):
            self._retained_population = None
            retained[1].destroy()

    @staticmethod
    def _delete_snapshot(path):
        if path:
            try:
                os.remove(path)
            except OSError:
                pass

    def _prepared_preview_key(self, graph, graph_hash, request, width, height):
        if not graph or request.get("preparedPreview") is False or request.get("comparison"):
            return None
        nodes, edges = graph.get("nodes", []), graph.get("edges", [])
        if len(nodes) not in (1, 2) or len(edges) != len(nodes) - 1:
            return None
        by_id = {node.get("id"): node for node in nodes}
        target = by_id.get(graph.get("targetNodeId"), {})
        source = target
        if len(nodes) == 2:
            if target.get("operation") != "hdri" or edges[0].get("target") != target.get("id"):
                return None
            source = by_id.get(edges[0].get("source"), {})
        if source.get("operation") not in ("source", "blender"):
            return None
        revisions = usd_graph.preview_dependency_revisions(graph)
        return (request.get("cameraSession"), graph_hash, revisions,
                request.get("samples"), request.get("maxSamples"))

    def _remember_prepared_preview(self, key, snapshot, stage, flat, graph_hash, postfx, shader_files):
        if key is None:
            return
        snapshot_size = os.path.getsize(snapshot)
        cache_budget = 768 * 1024 * 1024
        if snapshot_size > cache_budget:
            return
        previous = self.temp_usd_cache.pop(key, None)
        if previous is not None and previous["path"] != snapshot:
            self._discard_retained_population(previous["path"])
            self._delete_snapshot(previous["path"])
        while (len(self.temp_usd_cache) >= 3
               or snapshot_size + sum(item["size"] for item in self.temp_usd_cache.values()) > cache_budget):
            old = self.temp_usd_cache.pop(next(iter(self.temp_usd_cache)))
            self._discard_retained_population(old["path"])
            self._delete_snapshot(old["path"])
        self.temp_usd_cache[key] = {
            "path": snapshot, "graph_hash": graph_hash, "flat": flat, "state": self.stage_pool[graph_hash].copy(),
            "size": snapshot_size,
            "postfx": postfx, "anchor": self.scene_camera_anchor, "base_key": self.last_base_key,
            "fog_state": getattr(self, "_last_fog_state", None),
            "revisions": usd_graph.preview_dependency_revisions(stage=stage, extra_paths=shader_files),
        }

    def _lookup_prepared_preview(self, key, *, diagnostics=None):
        saved = self.temp_usd_cache.pop(key, None)
        if saved is None:
            return None
        revisions = saved["revisions"]
        current = usd_graph.preview_dependency_revisions(extra_paths=(item[0] for item in revisions))
        if revisions != current:
            usd_graph.reload_changed_preview_layers(revisions, current)
            usd_graph.clear_graph_caches()
        if not os.path.isfile(saved["path"]) or revisions != current:
            if diagnostics is not None:
                diagnostics.append(
                    "A USD layer or shader asset used by the cached preview changed."
                    if revisions != current else "The cached USD snapshot is missing."
                )
            self._discard_retained_population(saved["path"])
            if saved["path"] != self.temp_usd_path:
                self._delete_snapshot(saved["path"])
            return None
        self.temp_usd_cache[key] = saved
        return saved

    def _switch_retained_population(self, path, request, size_changed):
        if (size_changed or self.stage is None or request.get("ovrtxMode", "realtime") != "realtime"
                or request.get("comparison") or request.get("activeHairNodeId")
                or self.overlay_path
                or getattr(self, "_pose_overlay_handle", None) is not None
                or getattr(self, "_hair_topo_overlay_handle", None) is not None
                or getattr(self, "_facial_groom_overlay_handle", None) is not None
            or bool(getattr(self, "_facial_groom_handles", None))
                or getattr(self, "_transform_overlay_layer", None) is not None
                or getattr(self, "_live_ovstage_xforms", None)
                or self.live_groom_modified):
            self._discard_retained_population()
            return False

        # Reserve at most one inactive population. Keep headroom for a second
        # scene's renderer allocations and fall back when NVML is unavailable.
        _vram_cache["ts"] = 0.0
        used, total = _query_gpu_vram()
        if used is None or total is None or used >= total * 0.65:
            if self._retained_population is not None:
                phase("evicting inactive NVIDIA scene for VRAM headroom")
            self._discard_retained_population()
            return False

        retained = self._retained_population
        if retained is not None and retained[0] != path:
            self._discard_retained_population()
            retained = None
        cache = self.temp_usd_cache.values()
        outgoing = next((item for item in cache if item["path"] == self.temp_usd_path
                         and item.get("graph_hash") == self.last_graph_hash), None)
        if self._viewport_resolution_override is not None:
            # The prepared cache key still describes the original dimensions.
            outgoing = None
        if outgoing is None and retained is None:
            return False

        old_stage = self.stage
        old_ordinal = self.ordinal
        replacement = retained[1] if retained else ovstage.Stage("orchflow_ovrtx_" + uuid.uuid4().hex)
        try:
            self.renderer.detach_ovstage()
        except Exception as error:
            if retained is None:
                replacement.destroy()
            else:
                self._discard_retained_population()
            print(f"RTX retained population unavailable: {error}", file=sys.stderr, flush=True)
            return False
        self._retained_population = None
        try:
            if retained is not None:
                phase("restoring populated NVIDIA scene")
            self.renderer.attach_ovstage(replacement)
        except Exception as error:
            replacement.destroy()
            self.renderer.attach_ovstage(old_stage)
            print(f"RTX retained population unavailable: {error}", file=sys.stderr, flush=True)
            return False
        self.stage = replacement
        self.ordinal = retained[2] if retained else 0
        if outgoing is not None and self.temp_usd_path != path:
            self._retained_population = (self.temp_usd_path, old_stage, old_ordinal)
        else:
            old_stage.destroy()
        return retained is not None

    def _clear_anatomy_preview(self, *, remove_from_stage: bool = False):
        """Release all cached per-kind anatomy preview USD references and visibility overlay."""
        refs = getattr(self, "_anatomy_kind_refs", None) or {}
        for entry in refs.values():
            handle, path = entry.get("handle"), entry.get("path")
            if remove_from_stage and handle is not None and self.stage is not None:
                try:
                    ovstage.population.remove_usd(self.stage, handle)
                except Exception:
                    pass
            if path:
                self._delete_snapshot(path)
        self._anatomy_kind_refs = {}
        vis = getattr(self, "_anatomy_vis_overlay", None)
        if vis:
            if remove_from_stage and vis[1] is not None and self.stage is not None:
                try:
                    ovstage.population.remove_usd(self.stage, vis[1])
                except Exception:
                    pass
            if vis[2]:
                self._delete_snapshot(vis[2])
        self._anatomy_vis_overlay = None
        self._anatomy_target_paths_cache = None
        anatomy = getattr(self, "_anatomy_preview", None)
        if anatomy:
            self._delete_snapshot(anatomy[2])
            self._anatomy_preview = None

    def _populate_prepared_preview(self, new_usd_path, stage, request, size_changed, *, retain=False, resolution_override=None, reset_renderer=False):
        if getattr(self, "_anatomy_kind_refs", None) or getattr(self, "_anatomy_vis_overlay", None) or getattr(self, "_anatomy_preview", None):
            retain = False
            self._clear_anatomy_preview(remove_from_stage=False)
        if not retain:
            self._discard_retained_population()
        retained = retain and self._switch_retained_population(new_usd_path, request, size_changed)
        switched_to_empty_stage = self.ordinal == 0 and self._retained_population is not None
        old_pose_overlay = getattr(self, "_pose_overlay_path", None)
        self._pose_overlay_path = None
        old_hair_topo_overlay = getattr(self, "_hair_topo_overlay_path", None)
        self._hair_topo_overlay_path = None
        old_facial_groom_overlay = getattr(self, "_facial_groom_overlay_path", None)
        self._facial_groom_overlay_path = None

        old_overlay_path = self.overlay_path
        old_temp_path = self.temp_usd_path
        self._flush_stage_pool(keep_prepared=True)
        if (size_changed and self.last_width and self.renderer is not None) or (reset_renderer and self.renderer is not None):
            if self.stage is not None:
                try:
                    self.stage.destroy()
                except Exception:
                    pass
                self.stage = None
            try:
                self.renderer.destroy()
            except Exception:
                pass
            self.renderer = None
            self._ensure_initialized()
            self._pose_overlay_handle = None
            self._pose_overlay_seq = 0
            self._hair_topo_overlay_handle = None
            self._hair_topo_overlay_seq = 0
            self._facial_groom_overlay_handle = None
            self._facial_groom_overlay_seq = 0
            self._facial_groom_handles = {}
            self._facial_groom_paths = {}
            self._facial_known_curve_paths = {}
            self._facial_live_curve_names = {}
            self._fur_mask_overlay_handle = None
            self._fur_mask_overlay_path = None
            self.ordinal = 0
        elif not retained and not switched_to_empty_stage and self.stage is not None and (
            self.last_graph_hash is not None
            or self.ordinal > 0
            or getattr(self, "_pose_overlay_handle", None) is not None
            or getattr(self, "_hair_topo_overlay_handle", None) is not None
            or getattr(self, "_facial_groom_overlay_handle", None) is not None
            or bool(getattr(self, "_facial_groom_handles", None))
        ):
            try:
                self.renderer.detach_ovstage()
            except Exception:
                pass
            try:
                self.stage.destroy()
            except Exception:
                pass
            self.stage = ovstage.Stage("orchflow_ovrtx_" + uuid.uuid4().hex)
            self.renderer.attach_ovstage(self.stage)
            self._pose_overlay_handle = None
            self._pose_overlay_seq = 0
            self._hair_topo_overlay_handle = None
            self._hair_topo_overlay_seq = 0
            self._facial_groom_overlay_handle = None
            self._facial_groom_overlay_seq = 0
            self._facial_groom_handles = {}
            self._facial_groom_paths = {}
            self._facial_known_curve_paths = {}
            self._facial_live_curve_names = {}
            self._fur_mask_overlay_handle = None
            self._fur_mask_overlay_path = None
            self.ordinal = 0
        retained_paths = {item["path"] for item in self.temp_usd_cache.values()}
        for old_fp in (old_overlay_path, old_temp_path, old_pose_overlay, old_hair_topo_overlay, old_facial_groom_overlay):
            if old_fp != new_usd_path and old_fp not in retained_paths:
                self._delete_snapshot(old_fp)
        self.temp_usd_path = new_usd_path
        self._viewport_camera_dirty = False
        self._viewport_resolution_override = resolution_override
        if not retained:
            self.ordinal += 1
            target_label = _graph_target_label(request.get("graph"))
            phase(f"populating NVIDIA scene ({target_label})" if target_label else "populating NVIDIA scene")
            ovstage.population.open_usd(self.stage, self.temp_usd_path, ordinal=self.ordinal,
                time=float(request.get("frame", 0)) / stage.GetTimeCodesPerSecond())
            if getattr(self, "_initial_pose_points", None):
                self._swap_pose_overlay(self._initial_pose_points, apply_changes=False)
                ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
            phase("computing transform hierarchy")
            self.stage.compute_hierarchy(self.ordinal, self.ordinal,
                model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL)
            if resolution_override is not None:
                self._write_viewport_resolution()
            self.stage.advance_write_floor(self.ordinal).wait()

        self.overlay_path = None
        self._material_inspection_cache = None
        self._pin_mat_overlay_active = False
        self._pre_pin_overlay_path = None
        self._cache_mask_overlay_active = False
        self._pre_mask_overlay_path = None
        return retained

    def clear_scene(self):
        self._clear_anatomy_preview(remove_from_stage=False)
        self._flush_stage_pool()
        self.pending_groom_graph = None
        self.pending_groom_frame = None
        self.pending_cache_commit = None
        self.last_brush_upload = None
        self.last_brush_frame = None
        self.prepared_hair_node_id = None
        self.live_groom_modified = False
        if getattr(self, "_sync_engine", None) is not None:
            self._sync_engine.reset()
        self._last_sync_fallback_reason = None
        if self.renderer is not None:
            try:
                self.renderer.detach_ovstage()
            except Exception:
                pass
        if self.stage is not None:
            try:
                self.stage.destroy()
            except Exception:
                pass
            self.stage = None
        if self.temp_usd_path and os.path.isfile(self.temp_usd_path):
            try:
                os.remove(self.temp_usd_path)
            except Exception:
                pass
        if self.overlay_path and os.path.isfile(self.overlay_path):
            try:
                os.remove(self.overlay_path)
            except Exception:
                pass
        self.temp_usd_path = None
        self._viewport_resolution_override = None
        self.overlay_path = None
        self._material_inspection_cache = None
        self._pose_overlay_handle = None
        self._pose_overlay_seq = 0
        self._hair_topo_overlay_handle = None
        self._hair_topo_overlay_path = None
        self._hair_topo_overlay_seq = 0
        self._facial_groom_overlay_handle = None
        self._facial_groom_overlay_path = None
        self._facial_groom_overlay_seq = 0
        self._facial_groom_handles = {}
        self._facial_groom_paths = {}
        self._facial_known_curve_paths = {}
        self._facial_live_curve_names = {}
        self.base_layer = None
        self.mx_rule_selections = {}
        self.current_usd_stage = None
        self.last_outline_key = None
        self._outline_cache = None
        self.active_selection = []
        self.last_requested_selection = []
        self._material_users_cache = None
        self.last_graph_hash = None
        self.last_static_scene_key = None
        self.last_base_key = None
        self.last_camera_key = None
        self._viewport_camera_dirty = False
        self.ordinal = 0
        if self.renderer is not None:
            self.stage = ovstage.Stage("orchflow_ovrtx_" + uuid.uuid4().hex)
            self.renderer.attach_ovstage(self.stage)
            try:
                self.renderer.reset(0.0)
            except Exception:
                pass

    def prepared_globalskin_matches(self, request):
        """Reuse the exact populated preview for match feedback; never compile a second scene here."""
        raw = request.get('previewGraph')
        if not raw or not self.last_graph or self.current_usd_stage is None:
            return {'available': False}
        sample = float(request.get('frame', 0.0))
        if sample != getattr(self, '_population_sample', None):
            return {'available': False}
        graph = usd_graph.resolve_scene_parameters(json.loads(raw), sample)
        target = graph.get('targetNodeId')
        if target != request['graph'].get('targetNodeId') or target != self.last_graph.get('targetNodeId'):
            return {'available': False}

        def selection_key(value):
            normalized = dict(value)
            normalized['nodes'] = [dict(n, globalSkin={k: (n.get('globalSkin') or {}).get(k) for k in
                ('pluginFolder', 'slot', 'targetQuery', 'headTargetQuery', 'bodyTargetQuery')})
                if n.get('id') == target and n.get('operation') == 'globalskin' else n for n in value['nodes']]
            return usd_graph.graph_digest(normalized)

        if selection_key(graph) != selection_key(self.last_graph):
            return {'available': False}
        result = usd_graph.globalskin_matches({'graph': graph, 'frame': sample}, stage=self.current_usd_stage)
        return {'available': True, **result}

    def scene_children(self, request):
        phase("querying scene hierarchy", timeout=300, report=False)
        graph = request.get("graph")
        graph = json.loads(graph) if isinstance(graph, str) else graph
        graph = usd_graph.resolve_scene_parameters(graph, request.get("frame", 0.0))
        key = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest() if graph else request.get("path")
        if not key:
            raise ValueError("Choose a stage to inspect")
        reload_flag = bool(request.get("reload"))
        if (
            not reload_flag
            and self.current_usd_stage is not None
            and self.last_outline_key == key
            and not getattr(self, "_facial_groom_handles", None)
            and getattr(self, "_facial_groom_overlay_handle", None) is None
        ):
            return usd_graph.query_scene_children(self._material_inspection_stage(), request)
        if not reload_flag and self.current_usd_stage is not None and self.pending_groom_graph and self.pending_groom_graph[0] == graph:
            return usd_graph.query_scene_children(self.current_usd_stage, request)
        if reload_flag or self._outline_cache is None or self._outline_cache[0] != key:
            phase("evaluating scene hierarchy", timeout=300, report=False)
            if graph:
                prev_skip = getattr(usd_graph, "_SKIP_SIMULATION", False)
                usd_graph._SKIP_SIMULATION = True
                try:
                    stage, alive, _ = usd_graph.compile_graph(graph, reload_flag, frame=float(request.get('frame', 0)))
                finally:
                    usd_graph._SKIP_SIMULATION = prev_skip
            else:
                stage = Usd.Stage.Open(key)
                alive = []
                if stage and reload_flag:
                    stage.Reload()
            if not stage:
                raise ValueError("Unable to open scene hierarchy")
            self._outline_cache = (key, stage, alive)
        return usd_graph.query_scene_children(self._outline_cache[1], request)

    def close(self):
        self._flush_stage_pool()
        self._clear_anatomy_preview(remove_from_stage=False)
        if self.stage is not None:
            try:
                self.stage.destroy()
            except Exception:
                pass
            self.stage = None
        if self.renderer is not None:
            try:
                self.renderer.destroy()
            except Exception:
                pass
            self.renderer = None
        if self.temp_usd_path and os.path.isfile(self.temp_usd_path):
            try:
                os.remove(self.temp_usd_path)
            except Exception:
                pass
            self.temp_usd_path = None
        self.temp_usd_cache = {}
        self.last_base_key = None
        self.stage_pool = {}
        if self.overlay_path and os.path.isfile(self.overlay_path):
            try:
                os.remove(self.overlay_path)
            except Exception:
                pass
            self.overlay_path = None
        self._material_inspection_cache = None
        self._pose_overlay_handle = None
        self._pose_overlay_seq = 0
        self._hair_topo_overlay_handle = None
        self._hair_topo_overlay_path = None
        self._hair_topo_overlay_seq = 0
        self._facial_groom_overlay_handle = None
        self._facial_groom_overlay_path = None
        self._facial_groom_overlay_seq = 0
        self._facial_groom_handles = {}
        self._facial_groom_paths = {}
        self._facial_known_curve_paths = {}
        self._facial_live_curve_names = {}
        self.base_layer = None
        self.mx_rule_selections = {}

    def _resolve_facial_live_curve_name(self, kind: str, scope_path: str) -> str | None:
        live_names = getattr(self, "_facial_live_curve_names", None)
        if isinstance(live_names, dict) and live_names.get(kind):
            return live_names[kind]
        stage = getattr(self, "current_usd_stage", None)
        if stage is None:
            return None
        try:
            from pxr import UsdGeom as _UsdGeom
            scope_prim = stage.GetPrimAtPath(scope_path)
            if scope_prim and scope_prim.IsValid():
                for ch in scope_prim.GetChildren():
                    if ch.IsActive() and ch.IsA(_UsdGeom.BasisCurves):
                        return ch.GetName()
        except Exception:
            pass
        return None

    def _try_fast_facial_groom_delta(self, old_graph, new_graph):
        """Hot-swap eyebrow/eyelash BasisCurves via a lightweight USD overlay reference without
        re-populating the base MetaHuman/character stage in RTX."""
        if not isinstance(old_graph, dict) or not isinstance(new_graph, dict):
            return False
        if self.stage is None or self.current_usd_stage is None:
            return False

        if usd_graph.has_guided_strands(new_graph) or usd_graph.has_guided_strands(old_graph):
            return False

        def _strip_facial(g):
            out = {k: v for k, v in g.items() if k != "nodes"}
            nodes = []
            for n in g.get("nodes") or []:
                if isinstance(n, dict) and n.get("operation") == "hair":
                    h = n.get("hair")
                    if isinstance(h, dict):
                        nh = {k: v for k, v in h.items() if k not in ("eyebrow", "eyelash", "hairLocks")}
                        nodes.append({**n, "hair": nh})
                    else:
                        nodes.append({k: v for k, v in n.items() if k != "hair"})
                elif isinstance(n, dict) and n.get("operation") == "fur":
                    f = n.get("fur")
                    if isinstance(f, dict) and isinstance(f.get("textureAssignments"), list):
                        nf = {
                            **f,
                            "textureAssignments": [
                                {k: v for k, v in a.items() if k != "inlineMaskPng"} if isinstance(a, dict) else a
                                for a in f["textureAssignments"]
                            ],
                        }
                        nodes.append({**n, "fur": nf})
                    else:
                        nodes.append(n)
                else:
                    nodes.append(n)
            out["nodes"] = nodes
            return out

        def _trace_facial(msg):
            try:
                with open(os.path.join(tempfile.gettempdir(), "sublayer_facial_trace.log"), "a", encoding="utf-8") as _tf:
                    _tf.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
            except Exception:
                pass

        old_s = _strip_facial(old_graph)
        new_s = _strip_facial(new_graph)
        if old_s != new_s:
            # Handle first-time hair dict creation (old node had no 'hair' key, new node has default hair + facial)
            old_nodes = old_s.get("nodes") or []
            new_nodes = new_s.get("nodes") or []
            same_non_nodes = {k: v for k, v in old_s.items() if k != "nodes"} == {k: v for k, v in new_s.items() if k != "nodes"}
            only_default_hair_added = same_non_nodes and len(old_nodes) == len(new_nodes)
            if only_default_hair_added:
                for on, nn in zip(old_nodes, new_nodes):
                    if on == nn:
                        continue
                    if on.get("operation") == "hair" and nn.get("operation") == "hair" and "hair" not in on and isinstance(nn.get("hair"), dict):
                        if {k: v for k, v in on.items() if k != "hair"} == {k: v for k, v in nn.items() if k != "hair"}:
                            continue
                    only_default_hair_added = False
                    break
            if not only_default_hair_added:
                differences = []
                for key in sorted(set(old_s) | set(new_s)):
                    if key != "nodes" and old_s.get(key) != new_s.get(key):
                        differences.append(key)
                before_nodes = {n.get("id"): n for n in old_nodes}
                after_nodes = {n.get("id"): n for n in new_nodes}
                for node_id in before_nodes.keys() | after_nodes.keys():
                    before = before_nodes.get(node_id, {})
                    after = after_nodes.get(node_id, {})
                    for key in sorted(set(before) | set(after)):
                        if before.get(key) != after.get(key):
                            bv, av = before.get(key), after.get(key)
                            if isinstance(bv, dict) and isinstance(av, dict):
                                sub = [sk for sk in sorted(set(bv) | set(av)) if bv.get(sk) != av.get(sk)]
                                differences.append(f"node[{node_id}].{key}({','.join(sub[:6])})")
                            else:
                                differences.append(f"node[{node_id}].{key}")
                _trace_facial("skip: non-facial graph diff " + ", ".join(differences[:12]))
                return False

        # Find changed hair node(s) and which specific facial grooms actually changed
        def _active_hair_locks(locks):
            if not isinstance(locks, list):
                return []
            return [
                lk for lk in locks
                if isinstance(lk, dict) and lk.get("enabled", True) and len(lk.get("points") or []) >= 2
            ]

        changed_hair = []
        jitter_only = True
        lock_topology_changed = False
        noop_empty_lock_only = False
        old_by_id = {n.get("id"): n for n in (old_graph.get("nodes") or []) if isinstance(n, dict)}
        for n in new_graph.get("nodes") or []:
            if not isinstance(n, dict) or n.get("operation") != "hair":
                continue
            oh = (old_by_id.get(n.get("id")) or {}).get("hair") or {}
            nh = n.get("hair") or {}
            b_chg = oh.get("eyebrow") != nh.get("eyebrow")
            l_chg = oh.get("eyelash") != nh.get("eyelash")
            raw_k_chg = oh.get("hairLocks") != nh.get("hairLocks")
            k_chg = raw_k_chg and (_active_hair_locks(oh.get("hairLocks")) != _active_hair_locks(nh.get("hairLocks")))
            if b_chg or l_chg:
                jitter_only = False
            if k_chg:
                old_locks = _active_hair_locks(oh.get("hairLocks"))
                new_locks = _active_hair_locks(nh.get("hairLocks"))
                def topology(locks):
                    return [(lk.get("id"), lk.get("strandCount", 80), bool(lk.get("mirrorEnabled"))) for lk in locks]
                lock_topology_changed |= topology(old_locks) != topology(new_locks)
                jitter_only = jitter_only and (
                    [{k: v for k, v in lk.items() if k != "rootJitter"} for lk in old_locks]
                    == [{k: v for k, v in lk.items() if k != "rootJitter"} for lk in new_locks]
                )
            if raw_k_chg and not k_chg and not b_chg and not l_chg:
                noop_empty_lock_only = True
            if b_chg or l_chg or k_chg:
                if nh.get("simEnabled") and isinstance(nh.get("groomDeltas"), dict) and nh["groomDeltas"]:
                    delta_keys = tuple(nh["groomDeltas"].keys())
                    def _has_delta(scope_prefix):
                        return any(k == scope_prefix or k.startswith(scope_prefix + "/") or k.startswith(scope_prefix + "::") for k in delta_keys)
                    if (
                        (b_chg and _has_delta("/Scene/Eyebrow_Groom"))
                        or (l_chg and _has_delta("/Scene/Eyelash_Groom"))
                        or (k_chg and _has_delta("/Scene/HairLocks_Groom"))
                    ):
                        _trace_facial("skip: combed facial groom requires sim evaluation")
                        return False
                changed_hair.append((nh, b_chg, l_chg, k_chg))
        if not changed_hair:
            if noop_empty_lock_only:
                _trace_facial("noop: empty lock added/removed, keeping existing curves")
                return True
            if getattr(self, "_fur_mask_overlay_handle", None) is not None and old_s == new_s:
                last_h = getattr(self, "_fur_mask_last_inline_hash", None)
                cur_hashes = set()
                for n in (new_graph.get("nodes") or []):
                    if isinstance(n, dict) and n.get("operation") == "fur":
                        for a in ((n.get("fur") or {}).get("textureAssignments") or []):
                            if isinstance(a, dict) and a.get("inlineMaskPng"):
                                cur_hashes.add(hashlib.md5(str(a["inlineMaskPng"]).encode("ascii", errors="ignore")).hexdigest())
                if last_h and last_h in cur_hashes:
                    _trace_facial("noop: inlineMaskPng persisted after fur mask hot-swap")
                    return True
            _trace_facial("skip: no facial diff")
            return False

        # The legacy facial overlay replaces globally named groom scopes.
        # Evaluate active changes through the graph when nodes own separate locks.
        if sum(n.get("operation") == "hair" for n in new_graph.get("nodes", []) if isinstance(n, dict)) > 1:
            return False
        if usd_graph.has_foreign_hair_lock_scope(self.current_usd_stage, old_graph):
            _trace_facial("skip: upstream linked asset owns the legacy hair lock scope")
            return False
        scene_prim = self.current_usd_stage.GetPrimAtPath("/Scene")
        if scene_prim and any(child.GetName().startswith("HairLocks_Groom_") for child in scene_prim.GetChildren()):
            return False

        try:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir and _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            from pxr import Usd, UsdGeom
            import ovstage
            from eyebrow_node import apply_eyebrow, apply_eyelash, apply_hair_locks

            groom_update_started = time.perf_counter()
            phase("generating spline groom")
            scratch_dir = os.path.join(tempfile.gettempdir(), "sublayer_ovrtx_facial")
            os.makedirs(scratch_dir, exist_ok=True)
            if not hasattr(self, "_facial_groom_handles") or self._facial_groom_handles is None:
                self._facial_groom_handles = {}
            if not hasattr(self, "_facial_groom_paths") or self._facial_groom_paths is None:
                self._facial_groom_paths = {}
            if not hasattr(self, "_facial_known_curve_paths") or self._facial_known_curve_paths is None:
                self._facial_known_curve_paths = {}
            if not hasattr(self, "_facial_live_curve_names") or self._facial_live_curve_names is None:
                self._facial_live_curve_names = {}

            counts = []
            specs = [
                ("eyebrow", "/Scene/Eyebrow_Groom", 1),
                ("eyelash", "/Scene/Eyelash_Groom", 2),
                ("hairLocks", "/Scene/HairLocks_Groom", 3),
            ]

            def _hair_has_kind(nh_dict, k):
                if k == "eyebrow":
                    cfg = nh_dict.get("eyebrow")
                    return isinstance(cfg, dict) and len(cfg.get("points") or []) >= 2
                if k == "eyelash":
                    cfg = nh_dict.get("eyelash")
                    if not isinstance(cfg, dict):
                        return False
                    u_ok = bool(cfg.get("upperEnabled", True)) and len(cfg.get("upperPoints") or []) >= 2
                    l_ok = bool(cfg.get("lowerEnabled", True)) and len(cfg.get("lowerPoints") or []) >= 2
                    return u_ok or l_ok
                if k == "hairLocks":
                    locks = nh_dict.get("hairLocks")
                    return isinstance(locks, list) and any(
                        isinstance(lk, dict) and lk.get("enabled", True) and len(lk.get("points") or []) >= 2
                        for lk in locks
                    )
                return False

            for kind, _scope_path, chg_idx in specs:
                if any(item[chg_idx] for item in changed_hair):
                    if not any(item[chg_idx] and _hair_has_kind(item[0], kind) for item in changed_hair):
                        _trace_facial(f"skip: clearing {kind} requires full rebuild")
                        return False

            pending_overlays = []
            pending_live_names = {}
            for kind, scope_path, chg_idx in specs:
                if not any(item[chg_idx] for item in changed_hair):
                    continue
                ov_stage = Usd.Stage.CreateInMemory()
                _copy_stage_metrics(ov_stage, self.current_usd_stage)
                previous_lock_stage = None
                previous_lock_curves = []
                previous_lock_path = self._facial_groom_paths.get(kind)
                if kind == "hairLocks" and jitter_only:
                    previous_lock_stage = (
                        Usd.Stage.Open(previous_lock_path)
                        if previous_lock_path and os.path.isfile(previous_lock_path)
                        else self.current_usd_stage
                    )
                    previous_scope = previous_lock_stage.GetPrimAtPath(scope_path)
                    if previous_scope:
                        previous_lock_curves = [
                            prim for prim in previous_scope.GetChildren()
                            if prim.IsActive() and prim.IsA(UsdGeom.BasisCurves)
                        ]
                live_name = self._resolve_facial_live_curve_name(kind, scope_path)
                if kind == "hairLocks" and lock_topology_changed:
                    # RTX can retain the old curve allocation when its path is
                    # reused with a different strand count. Publish a new path.
                    live_name = None
                emitted_name = None
                for nh, b_chg, l_chg, k_chg in changed_hair:
                    if kind == "eyebrow" and b_chg:
                        brow_cfg = nh.get("eyebrow")
                        if isinstance(brow_cfg, dict) and len(brow_cfg.get("points") or []) >= 2:
                            r_b = apply_eyebrow(ov_stage, brow_cfg, mesh_stage=self.current_usd_stage, curves_name=live_name)
                            if r_b.get("curvesPath"):
                                emitted_name = r_b["curvesPath"].rsplit("/", 1)[-1]
                                live_name = emitted_name
                            counts.append(f"brow={r_b.get('strandCount')}")
                    elif kind == "eyelash" and l_chg:
                        lash_cfg = nh.get("eyelash")
                        if isinstance(lash_cfg, dict) and (
                            (lash_cfg.get("upperEnabled", True) and len(lash_cfg.get("upperPoints") or []) >= 2)
                            or (lash_cfg.get("lowerEnabled", True) and len(lash_cfg.get("lowerPoints") or []) >= 2)
                        ):
                            r_l = apply_eyelash(ov_stage, lash_cfg, mesh_stage=self.current_usd_stage, curves_name=live_name)
                            if r_l.get("curvesPath"):
                                emitted_name = r_l["curvesPath"].rsplit("/", 1)[-1]
                                live_name = emitted_name
                            counts.append(f"lash={r_l.get('strandCount')}")
                    elif kind == "hairLocks" and k_chg:
                        locks_cfg = nh.get("hairLocks")
                        if isinstance(locks_cfg, list) and locks_cfg:
                            r_k = apply_hair_locks(ov_stage, locks_cfg, mesh_stage=self.current_usd_stage, curves_name=live_name, time_code=Usd.TimeCode(getattr(self, "_population_sample", 0.0)))
                            if r_k.get("curvesPath"):
                                emitted_name = r_k["curvesPath"].rsplit("/", 1)[-1]
                                live_name = emitted_name
                            counts.append(f"locks={r_k.get('strandCount')}")
                if not emitted_name:
                    _trace_facial(f"skip: {kind} produced no curvesPath")
                    return False

                known_paths = self._facial_known_curve_paths.setdefault(kind, set())
                base_scope = self.current_usd_stage.GetPrimAtPath(scope_path)
                if base_scope and base_scope.IsValid():
                    for ch in base_scope.GetChildren():
                        if ch.IsA(UsdGeom.BasisCurves):
                            known_paths.add(str(ch.GetPath()))
                keep_cpath = f"{scope_path}/{emitted_name}"
                for old_cpath in list(known_paths):
                    if old_cpath != keep_cpath:
                        ov_stage.OverridePrim(old_cpath).SetActive(False)
                known_paths.add(keep_cpath)
                pending_live_names[kind] = emitted_name

                if previous_lock_stage is not None and len(changed_hair) == 1:
                    new_curves = [prim for prim in ov_stage.Traverse() if prim.IsA(UsdGeom.BasisCurves)]
                    if len(previous_lock_curves) == 1 and len(new_curves) == 1:
                        old_curve = UsdGeom.BasisCurves(previous_lock_curves[0])
                        new_curve = UsdGeom.BasisCurves(new_curves[0])
                        old_counts = old_curve.GetCurveVertexCountsAttr().Get()
                        new_counts = new_curve.GetCurveVertexCountsAttr().Get()
                        if old_counts == new_counts:
                            phase("updating hair-lock root points")
                            points = new_curve.GetPointsAttr().Get()
                            extent = new_curve.GetExtentAttr().Get()
                            curve_path = str(previous_lock_curves[0].GetPath())
                            initial_overlay = previous_lock_stage is self.current_usd_stage
                            if initial_overlay:
                                previous_lock_stage = Usd.Stage.CreateInMemory()
                                _copy_stage_metrics(previous_lock_stage, self.current_usd_stage)
                                old_curve = UsdGeom.BasisCurves.Define(previous_lock_stage, curve_path)
                                previous_lock_path = os.path.join(scratch_dir, f"hair_lock_points_{uuid.uuid4().hex}.usdc")
                            old_curve.CreatePointsAttr().Set(points)
                            old_curve.CreateExtentAttr().Set(extent)
                            # This file is the worker's small generated overlay.
                            # Keep it current for later renderer hierarchy updates.
                            staged_path = previous_lock_path + f".{uuid.uuid4().hex}.usdc"
                            try:
                                if not previous_lock_stage.GetRootLayer().Export(staged_path):
                                    raise RuntimeError("Unable to update the hair-lock preview overlay")
                                os.replace(staged_path, previous_lock_path)
                            finally:
                                if os.path.isfile(staged_path):
                                    os.remove(staged_path)
                            self._facial_live_curve_names[kind] = emitted_name
                            if getattr(self, "_facial_groom_overlay_handle", None) is not None:
                                ovstage.population.remove_usd(self.stage, self._facial_groom_overlay_handle)
                                self._facial_groom_overlay_handle = None
                                old_ov_path = getattr(self, "_facial_groom_overlay_path", None)
                                self._facial_groom_overlay_path = None
                                if old_ov_path and os.path.isfile(old_ov_path):
                                    try:
                                        os.remove(old_ov_path)
                                    except OSError:
                                        pass
                            if initial_overlay:
                                self._facial_groom_handles[kind] = ovstage.population.add_usd_reference(
                                    self.stage, previous_lock_path, "/",
                                )
                                self._facial_groom_paths[kind] = previous_lock_path
                                self.ordinal += 1
                                ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
                                self._viewport_camera_dirty = True
                                self._write_viewport_resolution()
                                self.stage.compute_hierarchy(
                                    self.ordinal, self.ordinal,
                                    model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
                                )
                                self.stage.advance_write_floor(self.ordinal).wait()
                            self._write_hair_points_to_ovstage([
                                (curve_path, np.ascontiguousarray(points, dtype=np.float32)),
                            ])
                            elapsed_ms = (time.perf_counter() - groom_update_started) * 1000.0
                            _trace_facial(
                                f"OK root-jitter point update strands={len(new_counts)} "
                                f"initial={initial_overlay} durationMs={elapsed_ms:.1f}"
                            )
                            return True

                seq = getattr(self, "_facial_groom_overlay_seq", 0) + 1
                self._facial_groom_overlay_seq = seq
                new_path = os.path.join(scratch_dir, f"orchflow_ovrtx_{kind}_{seq}_{uuid.uuid4().hex[:8]}.usdc")
                ov_stage.GetRootLayer().Export(new_path)
                pending_overlays.append((kind, new_path))

            if getattr(self, "_facial_groom_overlay_handle", None) is not None:
                ovstage.population.remove_usd(self.stage, self._facial_groom_overlay_handle)
                self._facial_groom_overlay_handle = None
                old_ov_path = getattr(self, "_facial_groom_overlay_path", None)
                self._facial_groom_overlay_path = None
                if old_ov_path and os.path.isfile(old_ov_path):
                    try:
                        os.remove(old_ov_path)
                    except OSError:
                        pass

            self._facial_live_curve_names.update(pending_live_names)
            for kind, new_path in pending_overlays:
                prev_handle = self._facial_groom_handles.get(kind)
                prev_path = self._facial_groom_paths.get(kind)
                if prev_handle is not None:
                    ovstage.population.remove_usd(self.stage, prev_handle)
                if kind == "hairLocks" and getattr(self, "_hair_topo_overlay_handle", None) is not None:
                    ovstage.population.remove_usd(self.stage, self._hair_topo_overlay_handle)
                    self._hair_topo_overlay_handle = None
                self._facial_groom_handles[kind] = ovstage.population.add_usd_reference(self.stage, new_path, "/")
                self._facial_groom_paths[kind] = new_path
                if prev_path and prev_path != new_path:
                    try:
                        os.remove(prev_path)
                    except OSError:
                        pass

            self.ordinal += 1
            ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
            self._viewport_camera_dirty = True
            self._write_viewport_resolution()
            self.stage.compute_hierarchy(
                self.ordinal,
                self.ordinal,
                model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
            )
            self.stage.advance_write_floor(self.ordinal).wait()
            _trace_facial(f"OK seq={self._facial_groom_overlay_seq} {' '.join(counts)}")
            return True
        except Exception as exc:
            _trace_facial(f"ERROR: {exc}")
            sys.stderr.write(f"[ovrtx] facial groom fast overlay failed: {exc}\n")
            return False

    def _compute_camera_params(self, request, width, height):
        transform_target, cur_trans = transform_gizmo_translation(
            self._current_render_graph, request.get("transformGizmoNodeId"), request.get('transformEdit')
        )
        fit_key = (request.get("cameraSession"), request.get("frameFit", 0))
        target_prim = request.get("frameTarget")
        if self.camera_fit_key != fit_key or not hasattr(self, "camera_anchor"):
            self.camera_anchor_translation = cur_trans
            self.camera_anchor_target = transform_target
            anchor = request.get("cameraAnchor")
            fitted = None
            if self.current_usd_stage and (target_prim or fit_key[1]):
                time_code = Usd.TimeCode(float(request.get("frame", 0)))
                if target_prim == "__cache_edit_target__":
                    import cache_edit
                    graph = self._current_render_graph or {}
                    node_id = request.get("activeCacheEditNodeId") or graph.get("targetNodeId")
                    cfg = next((node.get("cacheEdit") for node in graph.get("nodes", [])
                                if node.get("id") == node_id and node.get("operation") == "cache_edit"), None)
                    if isinstance(cfg, dict):
                        paths = [str(prim.GetPath()) for prim in cache_edit._collect_target_meshes(
                            self.current_usd_stage, cfg.get("targetQuery", ""), make_editable=False)]
                        if paths:
                            fitted = ViewportFramer.compute_camera_bounds(self.current_usd_stage, paths, time_code)
                else:
                    fitted = ViewportFramer.compute_camera_bounds(self.current_usd_stage, target_prim, time_code)
            self.camera_anchor = fitted if fitted is not None else self.scene_camera_anchor
            if (fitted is None and not target_prim and isinstance(anchor, dict) and fit_key[0]
                    and (anchor.get("session"), anchor.get("fit")) == fit_key):
                center, radius = anchor.get("center"), anchor.get("radius")
                if (isinstance(center, list) and len(center) == 3 and
                    all(isinstance(v, (int, float)) and math.isfinite(v) for v in center) and
                    isinstance(radius, (int, float)) and math.isfinite(radius) and radius > 0):
                    self.camera_anchor = (Gf.Vec3d(*center), radius)
                    translation = anchor.get("translation")
                    if (
                        transform_target is not None
                        and anchor.get("transformTarget") == transform_target
                        and isinstance(translation, list)
                        and len(translation) == 3
                        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in translation)
                    ):
                        self.camera_anchor_translation = translation
            req_anchor_center = request.get("anchorCenter")
            req_anchor_radius = request.get("anchorRadius")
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
            self.camera_fit_key = fit_key
        projection = str(request.get("projection") or "perspective")
        if projection not in ("perspective", "orthographic"):
            raise ValueError("Camera projection must be perspective or orthographic")
        is_ortho = projection == "orthographic"
        yaw = math.radians(float(request.get("yaw", 35)))
        pitch = math.radians(max(-90.0, min(90.0, float(request.get("pitch", 20)))))
        up_axis = str(request.get("upAxis", "Y")).upper()
        if up_axis == "Z":
            forward = Gf.Vec3d(math.sin(yaw)*math.cos(pitch), -math.cos(yaw)*math.cos(pitch), math.sin(pitch))
            right = Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0.0)
        else:
            forward = Gf.Vec3d(math.sin(yaw)*math.cos(pitch), math.sin(pitch), math.cos(yaw)*math.cos(pitch))
            right = Gf.Vec3d(math.cos(yaw), 0.0, -math.sin(yaw))
        camera_up = Gf.Cross(forward, right).GetNormalized()
        req_pan_x = float(request.get("panX", 0))
        req_pan_y = float(request.get("panY", 0))
        req_zoom = max(0.001, float(request.get("zoom", 1)))
        aspect = float(width) / float(max(height, 1))
        fit_half_fov = math.radians(22.5)
        sin_k = math.sin(math.atan(math.tan(fit_half_fov) * min(aspect, 1.0)))
        orbit_seq = request.get("orbitPivotSeq")
        if self.current_usd_stage and hasattr(self, "camera_anchor"):
            old_center, old_radius = Gf.Vec3d(self.camera_anchor[0]), self.camera_anchor[1]
            new_center = None
            if orbit_seq and orbit_seq != self._last_orbit_pivot_seq:
                self._last_orbit_pivot_seq = orbit_seq
                orbit_target = request.get("orbitPivotTarget")
                orbit_point = request.get("orbitPivotPoint")
                if is_volume_pick(self.current_usd_stage, orbit_target):
                    pass
                elif (
                    isinstance(orbit_point, (list, tuple))
                    and len(orbit_point) == 3
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in orbit_point)
                ):
                    new_center = Gf.Vec3d(float(orbit_point[0]), float(orbit_point[1]), float(orbit_point[2]))
                elif orbit_target:
                    sel_range = compute_selection_bounds(self.current_usd_stage, [orbit_target], float(request.get("frame", 0)))
                    if sel_range is not None and not sel_range.IsEmpty():
                        new_center = sel_range.GetMidpoint()
                if new_center is not None:
                    self.camera_anchor_translation = cur_trans
                    self.camera_anchor_target = transform_target
            elif transform_target != self.camera_anchor_target:
                self.camera_anchor_translation = cur_trans
                self.camera_anchor_target = transform_target
            elif cur_trans is not None and cur_trans != self.camera_anchor_translation:
                new_center = old_center + (Gf.Vec3d(*cur_trans) - Gf.Vec3d(*self.camera_anchor_translation))
                self.camera_anchor_translation = cur_trans
            if new_center is not None:
                old_pivot = old_center + right * req_pan_x * old_radius + camera_up * req_pan_y * old_radius
                if is_ortho:
                    delta = old_pivot - new_center
                    req_pan_x = float(Gf.Dot(delta, right)) / old_radius
                    req_pan_y = float(Gf.Dot(delta, camera_up)) / old_radius
                else:
                    old_dist = old_radius / sin_k * 1.15 * req_zoom
                    old_eye = old_pivot + forward * old_dist
                    delta = old_eye - new_center
                    new_dist = max(1e-4, float(Gf.Dot(delta, forward)))
                    req_pan_x = float(Gf.Dot(delta, right)) / old_radius
                    req_pan_y = float(Gf.Dot(delta, camera_up)) / old_radius
                    req_zoom = new_dist / (old_radius / sin_k * 1.15)
                self.camera_anchor = (new_center, old_radius)
                self._pending_camera_sync = {"panX": req_pan_x, "panY": req_pan_y, "zoom": req_zoom}
        center, radius = Gf.Vec3d(self.camera_anchor[0]), self.camera_anchor[1]
        center += right * req_pan_x * radius + camera_up * req_pan_y * radius
        fov = max(5.0, min(170.0, float(request.get("fov") or 45.0)))
        half_fov = math.radians(fov * 0.5)
        dof_enabled = bool(request.get("dofEnabled", False)) and not is_ortho
        focus_distance = max(0.01, float(request.get("focusDistance") or 5.0))
        f_stop = max(0.1, float(request.get("fStop") or 5.6))
        distance = radius / sin_k * 1.15 * req_zoom
        ortho_half_height = max(1e-5, distance * math.tan(fit_half_fov))
        ortho_half_width = ortho_half_height * aspect
        scene_radius = self.scene_camera_anchor[1] if hasattr(self, "scene_camera_anchor") else radius
        clip_radius = max(radius, scene_radius)
        trans_reach = Gf.Vec3d(*cur_trans).GetLength() if cur_trans else 0.0
        eye_distance = max(distance, clip_radius * 4.0 + trans_reach * 2.0, 1.0) if is_ortho else distance
        eye = center + forward * eye_distance
        self.last_camera_basis = {
            "origin": (float(eye[0]), float(eye[1]), float(eye[2])),
            "forward": (float(-forward[0]), float(-forward[1]), float(-forward[2])),
            "right": (float(right[0]), float(right[1]), float(right[2])),
            "up": (float(camera_up[0]), float(camera_up[1]), float(camera_up[2])),
            "tan_half_fov": float(math.tan(half_fov)),
            "aspect": aspect,
            "orthographic": is_ortho,
            "ortho_half_height": float(ortho_half_height),
        }
        matrix = Gf.Matrix4d().SetLookAt(eye, center, camera_up).GetInverse()
        self._last_camera_transform = usd_graph.decompose_camera_transform(
            matrix, self.current_usd_stage, Usd.TimeCode(float(request.get("frame", 0)))
        )
        # USD UsdGeomCamera apertures and focalLength are in tenths of a scene unit.
        # Viewport stages are normalized to meters (1.0 m/unit), so 1 mm = 0.01 tenths of a meter.
        # Standard 35mm full-frame sensor height = 24 mm -> 0.24 in USD aperture units.
        persp_v_aperture = 0.24
        persp_h_aperture = persp_v_aperture * aspect
        focal_length = persp_v_aperture / (2 * math.tan(half_fov))
        ortho_h_aperture = 20.0 * ortho_half_width
        ortho_v_aperture = 20.0 * ortho_half_height
        horizontal_aperture = ortho_h_aperture if is_ortho else persp_h_aperture
        vertical_aperture = ortho_v_aperture if is_ortho else persp_v_aperture
        effective_f_stop = f_stop if dof_enabled else 0.0
        near_clip = max(1e-4, min(clip_radius * 0.001, eye_distance * 0.001))
        far_clip = max(eye_distance * 100.0, clip_radius * 100.0, trans_reach * 10.0, near_clip * 1000.0)
        return {
            "projection": projection,
            "is_ortho": is_ortho,
            "matrix": matrix,
            "horizontal_aperture": horizontal_aperture,
            "vertical_aperture": vertical_aperture,
            "persp_horizontal_aperture": persp_h_aperture,
            "persp_vertical_aperture": persp_v_aperture,
            "ortho_horizontal_aperture": ortho_h_aperture,
            "ortho_vertical_aperture": ortho_v_aperture,
            "focal_length": focal_length,
            "focus_distance": focus_distance,
            "f_stop": effective_f_stop,
            "dof_enabled": dof_enabled,
            "clipping_range": (near_clip, far_clip),
        }

    def _update_camera(self, stage, request, width, height):
        cam_params = self._compute_camera_params(request, width, height)
        camera = UsdGeom.Camera.Define(stage, "/Render/Camera")
        camera.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
        camera.MakeMatrixXform().Set(cam_params["matrix"])
        camera.CreateHorizontalApertureAttr().Set(cam_params["persp_horizontal_aperture"])
        camera.CreateVerticalApertureAttr().Set(cam_params["persp_vertical_aperture"])
        camera.CreateFocalLengthAttr().Set(cam_params["focal_length"])
        camera.CreateFocusDistanceAttr().Set(cam_params["focus_distance"])
        camera.CreateFStopAttr().Set(cam_params["f_stop"])
        camera.CreateClippingRangeAttr().Set(cam_params["clipping_range"])

        ortho_cam = UsdGeom.Camera.Define(stage, "/Render/OrthoCamera")
        ortho_cam.CreateProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        ortho_cam.MakeMatrixXform().Set(cam_params["matrix"])
        ortho_cam.CreateHorizontalApertureAttr().Set(cam_params["ortho_horizontal_aperture"])
        ortho_cam.CreateVerticalApertureAttr().Set(cam_params["ortho_vertical_aperture"])
        ortho_cam.CreateFocalLengthAttr().Set(cam_params["focal_length"])
        ortho_cam.CreateFocusDistanceAttr().Set(cam_params["focus_distance"])
        ortho_cam.CreateFStopAttr().Set(0.0)
        ortho_cam.CreateClippingRangeAttr().Set(cam_params["clipping_range"])

        product_prim = stage.GetPrimAtPath("/Render/RenderProduct_Viewport")
        if product_prim and product_prim.IsValid():
            product_prim.CreateAttribute("omni:rtx:post:dof:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(cam_params["dof_enabled"])
            product_prim.CreateAttribute("omni:rtx:post:dof:overrideEnabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
        ortho_product = stage.GetPrimAtPath("/Render/RenderProduct_ViewportOrtho")
        if ortho_product and ortho_product.IsValid():
            ortho_product.CreateAttribute("omni:rtx:post:dof:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
            ortho_product.CreateAttribute("omni:rtx:post:dof:overrideEnabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)

    def _write_live_camera(self, active_cam_path, cam_params, *, update_aperture):
        self.ordinal += 1
        matrix = cam_params["matrix"]
        # Never replace the retained USD population source with a camera-only
        # document: future hierarchy updates must still see the full scene.
        with ovstage.PathDictionary(self.stage) as paths:
            cam_plist = paths.create_path_list_from_strings([active_cam_path])
            try:
                with self.stage.query_from_path_list(cam_plist) as cam_query:
                    self.stage.write_attribute(cam_query, "omni:xform", self.ordinal,
                        np.asarray(matrix, dtype=np.float64).reshape(1, 4, 4), is_array=False,
                        semantic=ovstage.AttributeSemantic.MATRIX).wait()
                    self.stage.write_attribute(cam_query, "omni:resetXformStack", self.ordinal,
                        np.asarray([True], dtype=np.bool_), is_array=False, semantic=0).wait()
                    self.stage.write_attribute(cam_query, "clippingRange", self.ordinal,
                        np.asarray([cam_params["clipping_range"]], dtype=np.float32),
                        is_array=False, semantic=0).wait()
                    self.stage.write_attribute(cam_query, "focalLength", self.ordinal,
                        np.asarray([cam_params["focal_length"]], dtype=np.float32),
                        is_array=False, semantic=0).wait()
                    self.stage.write_attribute(cam_query, "focusDistance", self.ordinal,
                        np.asarray([cam_params["focus_distance"]], dtype=np.float32),
                        is_array=False, semantic=0).wait()
                    self.stage.write_attribute(cam_query, "fStop", self.ordinal,
                        np.asarray([cam_params["f_stop"]], dtype=np.float32),
                        is_array=False, semantic=0).wait()
                    if update_aperture:
                        self.stage.write_attribute(cam_query, "horizontalAperture", self.ordinal,
                            np.asarray([cam_params["horizontal_aperture"]], dtype=np.float32),
                            is_array=False, semantic=0).wait()
                        self.stage.write_attribute(cam_query, "verticalAperture", self.ordinal,
                            np.asarray([cam_params["vertical_aperture"]], dtype=np.float32),
                            is_array=False, semantic=0).wait()
            finally:
                paths.destroy_path_list(cam_plist)
            for prod_path in _VIEWPORT_PRODUCTS:
                prod_plist = paths.create_path_list_from_strings([prod_path])
                try:
                    with self.stage.query_from_path_list(prod_plist) as prod_query:
                        prod_dof = cam_params["dof_enabled"] if prod_path == "/Render/RenderProduct_Viewport" else False
                        self.stage.write_attribute(prod_query, "omni:rtx:post:dof:enabled", self.ordinal,
                            np.asarray([prod_dof], dtype=np.bool_), is_array=False, semantic=0).wait()
                        self.stage.write_attribute(prod_query, "omni:rtx:post:dof:overrideEnabled", self.ordinal,
                            np.asarray([False], dtype=np.bool_), is_array=False, semantic=0).wait()
                finally:
                    paths.destroy_path_list(prod_plist)
        phase("computing transform hierarchy", timeout=60, report=False)
        self.stage.compute_hierarchy(
            self.ordinal,
            self.ordinal,
            model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
        )
        self.stage.advance_write_floor(self.ordinal).wait()
        self._viewport_camera_dirty = False

    def _eval_gizmo_stroke(self, request):
        gizmo_stroke = request.get("gizmoStroke")
        if (
            not isinstance(gizmo_stroke, (list, tuple))
            or len(gizmo_stroke) != 4
            or not self.current_usd_stage
            or not hasattr(self, "last_camera_basis")
        ):
            return None
        try:
            from viewport_bounds import raycast_stroke_polygons
            u0, v0, u1, v1 = [float(x) for x in gizmo_stroke]
            cb = self.last_camera_basis
            fwd = cb["forward"]
            rgt = cb["right"]
            upv = cb["up"]
            aspect = float(cb["aspect"])
            n_samples = 17
            ray_origins = []
            ray_dirs = []
            for k in range(n_samples):
                t_s = k / max(1, n_samples - 1)
                u_p = u0 + (u1 - u0) * t_s
                v_p = v0 + (v1 - v0) * t_s
                if cb.get("orthographic"):
                    ortho_hh = float(cb.get("ortho_half_height", 1.0))
                    ox = (u_p * 2.0 - 1.0) * ortho_hh * aspect
                    oy = (1.0 - v_p * 2.0) * ortho_hh
                    orig = cb["origin"]
                    rorig = (
                        orig[0] + rgt[0] * ox + upv[0] * oy,
                        orig[1] + rgt[1] * ox + upv[1] * oy,
                        orig[2] + rgt[2] * ox + upv[2] * oy,
                    )
                    rdir = fwd
                else:
                    sx = (u_p * 2.0 - 1.0) * float(cb["tan_half_fov"]) * aspect
                    sy = (1.0 - v_p * 2.0) * float(cb["tan_half_fov"])
                    rorig = cb["origin"]
                    rdir = (
                        fwd[0] + rgt[0] * sx + upv[0] * sy,
                        fwd[1] + rgt[1] * sx + upv[1] * sy,
                        fwd[2] + rgt[2] * sx + upv[2] * sy,
                    )
                ray_origins.append(rorig)
                ray_dirs.append(rdir)
            sd_x = (u1 - u0) * aspect
            sd_y = -(v1 - v0)
            screen_dir_world = (
                rgt[0] * sd_x + upv[0] * sd_y,
                rgt[1] * sd_x + upv[1] * sd_y,
                rgt[2] * sd_x + upv[2] * sd_y,
            )
            return raycast_stroke_polygons(
                self.current_usd_stage,
                ray_origins,
                ray_dirs,
                float(request.get("frame", 0)),
                screen_dir_world=screen_dir_world,
                camera_forward=fwd,
                view_conversion=None,
            )
        except Exception:
            return None

    def _read_pick_hit(self, frame, surface=False):
        render_vars = frame.render_vars
        point = None
        if "ovrtx_pick_hit" not in render_vars:
            sys.stderr.write(f"Ovrtx pick: no ovrtx_pick_hit render var (available: {list(render_vars.keys())})\n")
            return None, None
        try:
            with render_vars["ovrtx_pick_hit"].map(device=ovrtx.Device.CPU) as mapped:
                ids = np.array(np.from_dlpack(mapped["primPath"]), copy=True).ravel()
                if surface and ids.size and ids[0]:
                    magic = int(np.from_dlpack(mapped.params["magic"]).item())
                    version = int(np.from_dlpack(mapped.params["version"]).item())
                    if (magic, version) == (ovrtx.OVRTX_PICK_HIT_MAGIC, ovrtx.OVRTX_PICK_HIT_VERSION):
                        position = np.from_dlpack(mapped["worldPositionM"]).reshape(-1, 3)[0]
                        if np.isfinite(position).all():
                            point = position.tolist()
        except Exception as e:
            sys.stderr.write(f"Ovrtx read pick hit error: {e}\n")
            return None, None
        for hit_id in ids:
            if int(hit_id):
                try:
                    path = self.renderer.resolve_prim_path_id(int(hit_id))
                except Exception as e:
                    sys.stderr.write(f"Ovrtx resolve pick path error: {e}\n")
                    return None, None
                return self._scene_prim_for_pick(path), point
        return None, None

    def _scene_prim_for_pick(self, path):
        # Map renderer-internal paths (e.g. prototype/proxy children) to the
        # nearest prim that exists on the composed preview stage.
        if not path or not self.current_usd_stage:
            return path or None
        sdf_path = Sdf.Path(str(path))
        while sdf_path and sdf_path != Sdf.Path.absoluteRootPath:
            if self.current_usd_stage.GetPrimAtPath(sdf_path):
                return str(sdf_path)
            sdf_path = sdf_path.GetParentPath()
        return str(path)

    def _write_viewport_resolution(self, *, reset_path_tracing=False):
        # Population can reauthor render products from the original snapshot.
        # Restore the live size in the same ordinal before it reaches the renderer.
        if self._viewport_resolution_override is None:
            return
        resolution = np.asarray([self._viewport_resolution_override], dtype=np.int32)
        with ovstage.PathDictionary(self.stage) as paths:
            for path in _VIEWPORT_PRODUCTS:
                with paths.create_path_list_from_strings([path]) as path_list:
                    with self.stage.query_from_path_list(path_list) as query:
                        self.stage.write_attribute(query, "resolution", self.ordinal,
                            resolution, is_array=False, semantic=0).wait()
                        if reset_path_tracing:
                            self.stage.write_attribute(query, "omni:rtx:pt:samplesPerPixel", self.ordinal,
                                np.asarray([1], dtype=np.uint32), is_array=False, semantic=0).wait()

    def _resize_populated_stage(self, width, height, reset_path_tracing):
        phase("resizing NVIDIA viewport", timeout=120)
        # The attached renderer can fault on resolution changes. Destroy its
        # render products first, then commit the new size on the retained stage.
        self.renderer.detach_ovstage()
        self.renderer.destroy()
        self.renderer = None
        self.ordinal += 1
        self._viewport_resolution_override = (width, height)
        self._write_viewport_resolution(reset_path_tracing=reset_path_tracing)
        self.stage.advance_write_floor(self.ordinal).wait()
        self._ensure_initialized()
        self.active_selection = []
        self.last_requested_selection = []
        self._cuda_readback_cache.clear()
        self._pt_spp_at_one = reset_path_tracing
        self._pt_stall_count = 0
        self._pt_stall_rebuilt_for = None
        self.last_update_kind = "resize"

    def _apply_material_delta_path(self, new_path):
        """Swap the single material-delta reference on the live ovstage.

        Only the affected material/binding/transform opinions change; geometry already uploaded to the
        renderer is untouched and ovrtx restarts progressive accumulation on its own.
        """
        phase("applying material delta")
        self._replay_viewport_snapshot(new_path, getattr(self, "_population_sample", 0.0))
        # apply_usd_changes re-syncs /Render/RenderProduct_Viewport from temp_usd_path
        # (which has omni:rtx:pt:samplesPerPixel = 1 and maxBounces = 8); mark both to be re-synced.
        self._pt_spp_at_one = True
        self._pt_max_bounces = 8
        self._pt_stall_count = 0
        self.overlay_path = new_path
        self._material_inspection_cache = None

    def _replay_viewport_snapshot(self, new_path, sample_frame):
        """Restore the composed viewport population after a renderer-side reopen."""
        self.ordinal += 1
        wrapper = Sdf.Layer.CreateAnonymous("viewport-composed-overlay.usda")
        if self.base_layer is not None:
            # Stage settings come from the root layer. Replaying the snapshot
            # under a blank root falls back to centimeters and changes SSS
            # distances even though the material's authored inputs are intact.
            base_root = self.base_layer.pseudoRoot
            for key in base_root.ListInfoKeys():
                if key not in ("subLayers", "subLayerOffsets", "primChildren", "primOrder"):
                    wrapper.pseudoRoot.SetInfo(key, base_root.GetInfo(key))
        vis_overlay = getattr(self, "_visibility_overlay_path", None)
        clay_overlay = (
            getattr(self, "_hybrid_clay_path", None)
            if getattr(self, "_hybrid_clay_active", False)
            else None
        )
        if clay_overlay and not os.path.isfile(clay_overlay):
            clay_overlay = None
        fog_state = getattr(self, "_last_fog_state", None)
        if fog_state is not None:
            # Lighting, material and visibility edits reopen the snapshot.
            # Carry forward the fog settings already applied to the live products.
            preview = Usd.Stage.Open(wrapper)
            for path in _VIEWPORT_PRODUCTS:
                product = UsdRender.Product.Define(preview, path).GetPrim()
                fog.apply_atmosphere(product, *fog_state)
        wrapper.subLayerPaths = (
            ([vis_overlay] if vis_overlay else [])
            + ([clay_overlay] if clay_overlay else [])
            + ([new_path] if new_path else [])
            + [self.temp_usd_path]
        )
        # The base snapshot also repopulates its saved camera and lens state.
        self._viewport_camera_dirty = True
        tps = self.current_usd_stage.GetTimeCodesPerSecond() if self.current_usd_stage is not None else 24.0
        ovstage.population.open_usd_from_string(
            self.stage, wrapper.ExportToString(), ordinal=self.ordinal,
            time=sample_frame / max(1e-5, tps),
        )
        # Opening inline USD replaces the population's reference table. The
        # wrapper already contains the lighting/material delta.
        self._restore_population_overlays()
        self._write_viewport_resolution()
        self.stage.compute_hierarchy(self.ordinal, self.ordinal,
            model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL)
        self.stage.advance_write_floor(self.ordinal).wait()
        if getattr(self, "_live_ovstage_xforms", None):
            self._write_ovstage_xforms(self._live_ovstage_xforms)
        skel_bindings = getattr(self, "_ovrtx_skel_bindings", None)
        if skel_bindings and getattr(self, "live_poses", None):
            self._apply_live_pose_to_ovstage(list(skel_bindings.keys()), sample_frame)

    def _sync_viewport_visibility(self, isolated_prim, hidden_prims, force=False):
        """Apply viewport-only prim isolation/hiding in-place on the live ovstage."""
        if self.stage is None or self.current_usd_stage is None or not self.temp_usd_path:
            return
        prev_isolated = getattr(self, "_active_isolated_prim", None)
        prev_hidden = getattr(self, "_active_hidden_prims", [])
        if not force and isolated_prim == prev_isolated and hidden_prims == prev_hidden:
            return
        apply_viewport_visibility(
            self.current_usd_stage,
            isolated_prim,
            hidden_prims,
            frame=getattr(self, "_population_sample", 0.0),
        )
        old_vis_path = getattr(self, "_visibility_overlay_path", None)
        new_vis_path = None
        if isolated_prim or hidden_prims:
            session_text = self.current_usd_stage.GetSessionLayer().ExportToString()
            if session_text and session_text.strip():
                fd, new_vis_path = tempfile.mkstemp(prefix="sublayer-vis-", suffix=".usda")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(session_text)
                except Exception:
                    try:
                        os.remove(new_vis_path)
                    except OSError:
                        pass
                    raise
        self._visibility_overlay_path = new_vis_path
        self._apply_material_delta_path(self.overlay_path)
        if old_vis_path and old_vis_path != new_vis_path and os.path.isfile(old_vis_path):
            try:
                os.remove(old_vis_path)
            except OSError:
                pass
        self._active_isolated_prim = isolated_prim
        self._active_hidden_prims = list(hidden_prims)

    def _material_inspection_stage(self):
        """Compose the active MaterialX delta for inspector and picking queries."""
        source = self.current_usd_stage
        if source is None or not self.overlay_path:
            return source
        key = (source, self.overlay_path)
        if self._material_inspection_cache and self._material_inspection_cache[0] == key:
            return self._material_inspection_cache[1]
        delta = Sdf.Layer.FindOrOpen(self.overlay_path)
        stage = source
        if delta is not None and delta.customLayerData.get("orchflowMaterialXPreview"):
            session = Sdf.Layer.CreateAnonymous("materialx_inspection.usda")
            session.subLayerPaths = [delta.identifier, source.GetSessionLayer().identifier]
            stage = Usd.Stage.Open(source.GetRootLayer(), session, source.GetPathResolverContext()) or source
        self._material_inspection_cache = (key, stage)
        return stage

    def _write_pt_samples_per_pixel(self, target_spp):
        self.ordinal += 1
        with ovstage.PathDictionary(self.stage) as paths:
            for prod_path in _VIEWPORT_PRODUCTS:
                prod_plist = paths.create_path_list_from_strings([prod_path])
                try:
                    prod_query = self.stage.query_from_path_list(prod_plist)
                    self.stage.write_attribute(
                        prod_query,
                        "omni:rtx:pt:samplesPerPixel",
                        self.ordinal,
                        np.asarray([target_spp], dtype=np.uint32),
                        is_array=False,
                        semantic=0,
                    ).wait()
                finally:
                    paths.destroy_path_list(prod_plist)
        self.stage.compute_hierarchy(
            self.ordinal,
            self.ordinal,
            model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
        )
        self.stage.advance_write_floor(self.ordinal).wait()
        self._pt_spp_at_one = False
        self._pt_applied_target = target_spp

    def _restore_population_overlays(self):
        """Reattach active overlays omitted from the newly opened population."""
        added_overlay = False
        for handle_attr, path in (
            ("_pose_overlay_handle", getattr(self, "_pose_overlay_path", None)),
            ("_hair_topo_overlay_handle", getattr(self, "_hair_topo_overlay_path", None)),
            ("_fur_mask_overlay_handle", getattr(self, "_fur_mask_overlay_path", None)),
            ("_facial_groom_overlay_handle", getattr(self, "_facial_groom_overlay_path", None)),
        ):
            setattr(self, handle_attr, None)
            if path and os.path.isfile(path):
                setattr(self, handle_attr, ovstage.population.add_usd_reference(self.stage, path, "/"))
                added_overlay = True
        facial_paths = getattr(self, "_facial_groom_paths", None)
        if isinstance(facial_paths, dict) and facial_paths:
            self._facial_groom_handles = {}
            for kind, fpath in list(facial_paths.items()):
                if fpath and os.path.isfile(fpath):
                    self._facial_groom_handles[kind] = ovstage.population.add_usd_reference(self.stage, fpath, "/")
                    added_overlay = True
        if added_overlay:
            self.ordinal += 1
            ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)

    def _recover_stalled_ovstage(self, request, render_mode, target_spp):
        """Rebuild the live ovstage in place from the existing preview snapshot & overlays
        when ovrtx path-tracing accumulation stalls at sample 1 across multiple refinement steps."""
        if not self.temp_usd_path or not os.path.isfile(self.temp_usd_path) or self.renderer is None:
            return False
        try:
            self.renderer.detach_ovstage()
        except Exception:
            pass
        if self.stage is not None:
            try:
                self.stage.destroy()
            except Exception:
                pass
        self.stage = ovstage.Stage("orchflow_ovrtx_" + uuid.uuid4().hex)
        self.renderer.attach_ovstage(self.stage)
        self.ordinal = 0
        self._replay_viewport_snapshot(self.overlay_path, float(request.get("frame", 0)))
        self.last_camera_key = None
        self._viewport_camera_dirty = False
        self.last_width = 0
        self.last_height = 0
        self.last_requested_selection = []
        self.active_selection = []
        self._pt_spp_at_one = (render_mode == "pathTracing" and target_spp > 1)
        self._pt_max_bounces = 8
        self._pt_stall_count = 0
        return True

    def _write_hair_points_to_ovstage(self, updates):
        if not updates:
            return
        self.ordinal += 1
        dl_vec3 = ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat, 32, 3)
        with ovstage.PathDictionary(self.stage) as paths:
            for prim_path, pts_buf in updates:
                pl = paths.create_path_list_from_strings([prim_path])
                try:
                    q = self.stage.query_from_path_list(pl)
                    dt = ovstage.make_dltensor(pts_buf, dtype=dl_vec3, shape=[len(pts_buf)])
                    placement = (
                        ovstage.Placement.from_dlpack_device(pts_buf)
                        if not isinstance(pts_buf, np.ndarray) and hasattr(pts_buf, "__dlpack_device__")
                        else None
                    )
                    self.stage.write_attribute(
                        q,
                        "points",
                        self.ordinal,
                        [dt],
                        is_array=True,
                        semantic=ovstage.AttributeSemantic.POINT,
                        placement=placement,
                    ).wait()
                finally:
                    paths.destroy_path_list(pl)
        self.stage.advance_write_floor(self.ordinal).wait()

    def _write_mesh_points_and_normals_to_ovstage(self, updates):
        """Fast in-memory write of skinned mesh points (and vertex normals) directly to ovstage."""
        if not updates or self.stage is None:
            return
        self.ordinal += 1
        dl_vec3 = ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat, 32, 3)
        with ovstage.PathDictionary(self.stage) as paths:
            for item in updates:
                prim_path, pts_buf = item[0], item[1]
                nrm_buf = item[2] if len(item) > 2 else None
                pts_np = pts_buf if hasattr(pts_buf, "__dlpack_device__") else np.ascontiguousarray(pts_buf, dtype=np.float32)
                pts_placement = ovstage.Placement.from_dlpack_device(pts_np) if not isinstance(pts_np, np.ndarray) and hasattr(pts_np, "__dlpack_device__") else None
                pl = paths.create_path_list_from_strings([prim_path])
                try:
                    q = self.stage.query_from_path_list(pl)
                    dt_p = ovstage.make_dltensor(pts_np, dtype=dl_vec3, shape=[len(pts_np)])
                    self.stage.write_attribute(
                        q,
                        "points",
                        self.ordinal,
                        [dt_p],
                        is_array=True,
                        semantic=ovstage.AttributeSemantic.POINT,
                        placement=pts_placement,
                    ).wait()
                    if nrm_buf is not None and len(nrm_buf) == len(pts_np):
                        nrm_np = nrm_buf if hasattr(nrm_buf, "__dlpack_device__") else np.ascontiguousarray(nrm_buf, dtype=np.float32)
                        nrm_placement = ovstage.Placement.from_dlpack_device(nrm_np) if not isinstance(nrm_np, np.ndarray) and hasattr(nrm_np, "__dlpack_device__") else None
                        dt_n = ovstage.make_dltensor(nrm_np, dtype=dl_vec3, shape=[len(nrm_np)])
                        try:
                            self.stage.write_attribute(
                                q,
                                "normals",
                                self.ordinal,
                                [dt_n],
                                is_array=True,
                                semantic=ovstage.AttributeSemantic.NORMAL,
                                placement=nrm_placement,
                            ).wait()
                        except Exception:
                            pass
                finally:
                    paths.destroy_path_list(pl)
        self.stage.advance_write_floor(self.ordinal).wait()

    def _write_hair_display_colors_to_ovstage(self, color_updates):
        if not color_updates:
            return
        self.ordinal += 1
        dl_vec3 = ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat, 32, 3)
        with ovstage.PathDictionary(self.stage) as paths:
            for prim_path, colors_np in color_updates:
                pl = paths.create_path_list_from_strings([prim_path])
                try:
                    q = self.stage.query_from_path_list(pl)
                    dt = ovstage.make_dltensor(colors_np, dtype=dl_vec3, shape=[len(colors_np)])
                    self.stage.write_attribute(
                        q,
                        "primvars:displayColor",
                        self.ordinal,
                        [dt],
                        is_array=True,
                        semantic=ovstage.AttributeSemantic.COLOR,
                    ).wait()
                finally:
                    paths.destroy_path_list(pl)
        self.stage.advance_write_floor(self.ordinal).wait()

    def _update_hair_pin_overlay(self, active, color_updates):
        """Show/hide per-strand pin colors on the live ovstage without mutating source USD."""
        if active and color_updates:
            if not self._pin_mat_overlay_active:
                from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
                self._pre_pin_overlay_path = self.overlay_path
                layer = Sdf.Layer.CreateAnonymous(".usda")
                if self._pre_pin_overlay_path and os.path.isfile(self._pre_pin_overlay_path):
                    layer.subLayerPaths.append(self._pre_pin_overlay_path)
                st = Usd.Stage.Open(layer)
                mat_path = Sdf.Path("/__OrchFlowPinPreviewMat")
                mat = UsdShade.Material.Define(st, mat_path)
                surf = UsdShade.Shader.Define(st, mat_path.AppendChild("PreviewSurface"))
                surf.CreateIdAttr("UsdPreviewSurface")
                surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
                reader = UsdShade.Shader.Define(st, mat_path.AppendChild("DisplayColorReader"))
                reader.CreateIdAttr("UsdPrimvarReader_float3")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
                reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set((0.14, 0.13, 0.13))
                out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
                surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
                mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
                for prim_path, colors_np in color_updates:
                    over_prim = st.OverridePrim(prim_path)
                    UsdShade.MaterialBindingAPI.Apply(over_prim).Bind(
                        mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                    )
                    UsdGeom.PrimvarsAPI(over_prim).CreatePrimvar(
                        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
                    ).Set(Vt.Vec3fArray.FromNumpy(colors_np))
                fd, pin_path = tempfile.mkstemp(prefix="ovrtx_pin_", suffix=".usda")
                os.close(fd)
                layer.Export(pin_path)
                old_pin = self._pin_overlay_path
                self._pin_overlay_path = pin_path
                self._apply_material_delta_path(pin_path)
                if old_pin and old_pin != pin_path and os.path.isfile(old_pin):
                    try:
                        os.remove(old_pin)
                    except OSError:
                        pass
                self._pin_mat_overlay_active = True
                return True
            else:
                self._write_hair_display_colors_to_ovstage(color_updates)
                return True
        elif not active and self._pin_mat_overlay_active:
            restore_path = self._pre_pin_overlay_path
            self._pin_mat_overlay_active = False
            self._pre_pin_overlay_path = None
            self._apply_material_delta_path(restore_path)
            if self._pin_overlay_path and os.path.isfile(self._pin_overlay_path):
                try:
                    os.remove(self._pin_overlay_path)
                except OSError:
                    pass
                self._pin_overlay_path = None
            return True
        return False

    def _sync_live_points_to_ovstage(self, sample_frame):
        """Re-push any time-sampled Mesh/BasisCurves points from current_usd_stage to ovstage.

        ovstage.population.apply_usd_changes re-syncs points from temp_usd_path (which is not
        re-exported during fast cache_edit / cloth sim steps), so call this after mask/material
        delta swaps to preserve the simulated/sculpted garment pose.
        """
        if self.stage is None or self.current_usd_stage is None:
            return
        import cache_edit as _ce

        tc = Usd.TimeCode(float(sample_frame))
        skel_ctx = _ce._build_skel_context(self.current_usd_stage)
        updates = []
        skinned_skels = set()
        for p in self.current_usd_stage.Traverse():
            if p.IsInstanceProxy():
                continue
            if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.BasisCurves):
                pa = UsdGeom.PointBased(p).GetPointsAttr()
                if pa and pa.GetNumTimeSamples() >= 1:
                    pp = str(p.GetPath())
                    binding = skel_ctx.get(pp) if p.IsA(UsdGeom.Mesh) else None
                    if binding is not None and binding[0].HasJointInfluences() and not p.GetCustomDataByKey(_ce._CLOTH_SKIN_BAKED):
                        skinned_skels.add(str(binding[1].GetPrim().GetPath()))
                        continue
                    pts_val = pa.Get(tc)
                    if pts_val is not None and len(pts_val) > 0:
                        updates.append((pp, np.ascontiguousarray(pts_val, dtype=np.float32)))
        if updates:
            self._write_hair_points_to_ovstage(updates)
        if skinned_skels:
            bindings = self._cache_stage_skel_bindings(self.current_usd_stage, sample_frame)
            targets = [s for s in skinned_skels if s in bindings]
            if targets:
                self._apply_live_pose_to_ovstage(targets, sample_frame)

    def _composite_cache_mask_overlay(self, pixels, active_graph, request, width, height):
        """Composite translucent magenta vertex-mask overlay directly onto the rendered RGBA/RGB image.

        Avoids ovstage.population.apply_usd_changes (~13s freeze on heavy Path Tracing scenes)
        and keeps real garment materials/lighting visible underneath the painted pin mask.
        """
        basis = getattr(self, "last_camera_basis", None)
        if basis is None or self.current_usd_stage is None or not isinstance(active_graph, dict):
            return pixels
        cache_brush = request.get("cacheBrush")
        ctid_m = (
            (cache_brush.get("nodeId") if isinstance(cache_brush, dict) else None)
            or request.get("activeCacheEditNodeId")
            or active_graph.get("targetNodeId")
        )
        mask_cfg = None
        for n in active_graph.get("nodes") or []:
            if n.get("id") == ctid_m and n.get("operation") == "cache_edit":
                mask_cfg = n.get("cacheEdit")
                break
        if not isinstance(mask_cfg, dict):
            return pixels
        try:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            import cache_edit as _ce

            target_q = str(mask_cfg.get("targetQuery") or "")
            prims = _ce._collect_target_meshes(self.current_usd_stage, target_q, make_editable=False)
            if not prims:
                return pixels
            c_frame = float(request.get("frame", 0.0))
            tc = Usd.TimeCode(c_frame)
            xf_cache = UsdGeom.XformCache(tc)
            mask_map = mask_cfg.get("maskWeights") if isinstance(mask_cfg.get("maskWeights"), dict) else {}
            stage_id = id(self.current_usd_stage)
            frame_key = round(c_frame, 4)

            origin = np.asarray(basis["origin"], dtype=np.float32)
            fwd = np.asarray(basis["forward"], dtype=np.float32)
            right = np.asarray(basis["right"], dtype=np.float32)
            up = np.asarray(basis["up"], dtype=np.float32)
            tan_hf = max(1.0e-5, float(basis["tan_half_fov"]))
            aspect = max(1.0e-5, float(basis["aspect"]))
            is_ortho_mask = bool(basis.get("orthographic"))
            ortho_hh = max(1.0e-5, float(basis.get("ortho_half_height", 1.0)))

            mask_buf = None
            skel_ctx = None
            active_layer_id = str(mask_cfg.get("activeLayerId") or "")
            for prim in prims:
                pp = str(prim.GetPath())
                sess = (
                    _ce._CACHE_SESSIONS.get((stage_id, pp, frame_key, active_layer_id))
                    or _ce._CACHE_SESSIONS.get((stage_id, pp, None, active_layer_id))
                    or next(
                        (
                            s
                            for (sid, path, _fk, _lid), s in reversed(list(_ce._CACHE_SESSIONS.items()))
                            if sid == stage_id and path == pp
                        ),
                        None,
                    )
                )
                if sess is not None:
                    sess.sync_mask_from_gpu()
                    pts_w = sess.pos_world
                    weights = sess.mask
                else:
                    mesh = UsdGeom.Mesh(prim)
                    pa = mesh.GetPointsAttr()
                    if not pa:
                        continue
                    raw_pts = pa.Get(tc if pa.GetNumTimeSamples() > 0 else Usd.TimeCode.Default())
                    if raw_pts is None or len(raw_pts) == 0:
                        continue
                    weights = _ce.decode_mesh_mask(mask_map.get(pp), len(raw_pts))
                    if float(weights.max()) <= 0.02:
                        continue
                    local_np = None
                    if not prim.GetCustomDataByKey(_ce._CLOTH_SKIN_BAKED):
                        if skel_ctx is None:
                            skel_ctx = _ce._build_skel_context(self.current_usd_stage)
                        binding = skel_ctx.get(pp)
                        if binding is not None and binding[0].HasJointInfluences():
                            local_np = _ce._skinned_cloth_local_points(mesh, binding, tc)
                    if local_np is None:
                        local_np = np.asarray(raw_pts, dtype=np.float32)
                    wm = np.asarray(xf_cache.GetLocalToWorldTransform(prim), dtype=np.float32)
                    pts_w = _ce._points_to_world_np(local_np, wm, np)

                sel = weights > 0.02
                if not np.any(sel):
                    continue
                pw = pts_w[sel]
                sw = weights[sel]
                rel = pw - origin
                z = rel @ fwd
                in_front = z > 1.0e-4
                if not np.any(in_front):
                    continue
                rel = rel[in_front]
                z = z[in_front]
                sw = sw[in_front]
                if is_ortho_mask:
                    nx = (rel @ right) / (ortho_hh * aspect)
                    ny = (rel @ up) / ortho_hh
                else:
                    nx = (rel @ right) / (z * tan_hf * aspect)
                    ny = (rel @ up) / (z * tan_hf)
                in_view = (nx >= -1.02) & (nx <= 1.02) & (ny >= -1.02) & (ny <= 1.02)
                if not np.any(in_view):
                    continue
                px = np.clip(np.round((0.5 + 0.5 * nx[in_view]) * (width - 1)).astype(np.int32), 0, width - 1)
                py = np.clip(np.round((0.5 - 0.5 * ny[in_view]) * (height - 1)).astype(np.int32), 0, height - 1)
                sw = sw[in_view]
                if mask_buf is None:
                    mask_buf = np.zeros((height, width), dtype=np.float32)
                np.maximum.at(mask_buf, (py, px), sw)

            if mask_buf is None:
                return pixels
            # Fast 3x3 dilation so discrete mesh vertices form a smooth translucent overlay
            dil = mask_buf.copy()
            dil[1:, :] = np.maximum(dil[1:, :], mask_buf[:-1, :])
            dil[:-1, :] = np.maximum(dil[:-1, :], mask_buf[1:, :])
            dil2 = dil.copy()
            dil2[:, 1:] = np.maximum(dil2[:, 1:], dil[:, :-1])
            dil2[:, :-1] = np.maximum(dil2[:, :-1], dil[:, 1:])

            out = pixels.copy()
            alpha = (dil2 * 0.62)[:, :, None]
            tint = np.array([232.0, 44.0, 126.0], dtype=np.float32)
            rgb = out[:, :, :3].astype(np.float32)
            out[:, :, :3] = np.clip(rgb * (1.0 - alpha) + tint * alpha, 0.0, 255.0).astype(np.uint8)
            return out
        except Exception:
            return pixels

    def _active_anatomy_sessions(self, request, graph=None):
        import cache_edit

        graph = graph if isinstance(graph, dict) else getattr(self, "_current_render_graph", None)
        if not isinstance(graph, dict) or self.current_usd_stage is None:
            return [], None
        node_id = request.get("activeCacheEditNodeId") or graph.get("targetNodeId")
        cfg = next((node.get("cacheEdit") for node in graph.get("nodes", [])
                    if node.get("id") == node_id and node.get("operation") == "cache_edit"), None)
        if not isinstance(cfg, dict):
            return [], None
        frame = float(request.get("frame", 0.0))
        wants_restore = (
            (request.get("nativePopup") and request.get("popupMode") == "cloth")
            or isinstance(request.get("ecorcheVis"), dict)
            or bool(request.get("cacheBrush"))
        )
        if wants_restore and cfg.get("anatomyFits"):
            fits = cfg["anatomyFits"]
            restore_key = (id(self.current_usd_stage), frame, node_id, cfg.get("targetQuery"),
                           cfg.get("activeLayerId"), cfg.get("ecorchePath"),
                           tuple(cfg.get("ecorcheOffset") or (0., 0., 0.)),
                           tuple(cfg.get("ecorcheScale") or (1., 1., 1.)),
                           tuple(sorted((path, record.get("fingerprint")) for path, record in fits.items())))
            if getattr(self, "_anatomy_restore_key", None) != restore_key:
                self._anatomy_restore_key = restore_key
                cache_edit.restore_anatomy_fits(self.current_usd_stage, cfg, frame)
        sessions = cache_edit.prepared_anatomy_sessions(self.current_usd_stage, cfg, frame)
        return sessions, cfg

    def _sync_anatomy_mesh_preview(self, request, graph):
        """Populate private shaded anatomical meshes in RTX with per-kind caching and fast visibility toggles.

        Each anatomy kind (bone, muscle, fat, cartilage) is exported into its own USD reference
        once and kept alive on ovstage. Toggling vBone/vMusc/vFat/vCart/vSkin simply updates a
        tiny ~500-byte visibility overlay instead of recomputing 600k CPU normals and rewriting a
        25 MB .usdc file to disk on every toggle!
        """
        from pxr import UsdShade
        from ecorche_scene import build_procedural_ecorche, load_external_ecorche
        import cache_edit

        vis = request.get("ecorcheVis") if isinstance(request.get("ecorcheVis"), dict) else None
        if not isinstance(vis, dict):
            return False

        brush = request.get("cacheBrush") or {}
        if not isinstance(brush, dict):
            brush = {}
        hide_skin = not vis.get("skin", True)
        enabled = tuple(kind for kind in ("bone", "muscle", "fat", "cartilage") if vis.get(kind))

        refs = getattr(self, "_anatomy_kind_refs", None)
        if refs is None:
            refs = {}
            self._anatomy_kind_refs = refs
        vis_overlay = getattr(self, "_anatomy_vis_overlay", None)
        if not enabled and not hide_skin and not refs and vis_overlay is None:
            return False

        sessions, cfg = self._active_anatomy_sessions(request, graph)
        target_paths = ()
        if hide_skin and cfg:
            tp_key = (id(self.current_usd_stage), str(cfg.get("targetQuery", "")))
            tp_cache = getattr(self, "_anatomy_target_paths_cache", None)
            if tp_cache and tp_cache[0] == tp_key:
                target_paths = tp_cache[1]
            else:
                target_paths = tuple(str(p.GetPath()) for p in cache_edit._collect_target_meshes(
                    self.current_usd_stage, cfg.get("targetQuery", ""), make_editable=False))
                self._anatomy_target_paths_cache = (tp_key, target_paths)

        stage_key = (id(self.stage), self.temp_usd_path)
        if refs and any(entry.get("stage_key") != stage_key for entry in refs.values()):
            self._clear_anatomy_preview(remove_from_stage=False)
            refs = self._anatomy_kind_refs
            vis_overlay = None

        live_fat = bool(brush.get("anatomyRelax") and not brush.get("commitUsd"))
        has_brush_edit = bool(brush) and not (
            brush.get("dotAction") in ("add", "remove", "togglePin", "clear", "facePreset")
        )
        bodies_by_kind = {k: [] for k in enabled}
        fast_fat = []
        for session in (sessions if enabled else []):
            path, offset, scale = session._ecorche_settings(cfg)
            fitted = getattr(getattr(session, "newton_tissue", None), "ecorche_bodies", None)
            if not fitted:
                fitted = getattr(session, "_cached_ecorche_bodies", None)
                if not fitted:
                    try:
                        fitted = load_external_ecorche(path, session.anatomy_atlas, offset=offset, scale_xyz=scale) if path else build_procedural_ecorche(session.anatomy_atlas)
                        session._cached_ecorche_bodies = fitted
                    except ValueError as exc:
                        sys.stderr.write(f"Skipping anatomy preview for {getattr(session, 'prim_path', '?')}: {exc}\n")
                        continue
            for b in fitted:
                if b.kind in bodies_by_kind and b.kind != "fat" and (b.kind != "muscle" or b.muscle_scale > 1e-6):
                    if len(b.tris):
                        bodies_by_kind[b.kind].append(b)
            if "fat" in bodies_by_kind:
                tissue = getattr(session, "newton_tissue", None)
                cached = getattr(tissue, "_conforming_fat_body", None) if tissue is not None else None
                fast_solver = getattr(tissue, "_live_fast_solver", None) if tissue is not None else None
                if live_fat and fast_solver is not None and cached is not None and len(cached.tris):
                    fat = cached
                    fast_fat.append((fat, fast_solver))
                elif not has_brush_edit and cached is not None and len(cached.tris) and "fat" in refs:
                    # Reuse cached fat mesh during pure camera orbit / v-view toggle (0 ms!)
                    fat = cached
                else:
                    fat = tissue.conforming_fat_preview() if tissue is not None else None
                if fat is not None and len(fat.tris):
                    bodies_by_kind["fat"].append(fat)

        colors = {
            "bone": (0.78, 0.71, 0.56),
            "muscle": (0.48, 0.055, 0.045),
            "fat": (0.86, 0.59, 0.16),
            "cartilage": (0.15, 0.55, 0.59),
        }
        root = "/__SublayerAnatomyPreview"
        pop_changed = False
        in_place_updates = []

        # 1. Populate or update only the enabled kinds whose geometry actually changed!
        for kind in enabled:
            group = bodies_by_kind.get(kind) or []
            if not group:
                continue
            kind_sig = (stage_key, tuple((id(b), len(b.verts), len(b.tris)) for b in group))
            existing = refs.get(kind)
            if existing is not None and existing.get("sig") == kind_sig:
                if has_brush_edit:
                    moving_kinds = ("fat",) if brush.get("anatomyRelax") else enabled
                    if kind in moving_kinds:
                        if kind == "fat" and len(group) == 1 and len(fast_fat) == 1 and fast_fat[0][0] is group[0]:
                            vertices, normals = fast_fat[0][1].preview_buffers(group[0].tris)
                        else:
                            for fat_body, fast_solver in fast_fat:
                                if any(fat_body is b for b in group):
                                    fat_body.verts = fast_solver.preview_buffers(fat_body.tris)[0].numpy()
                            from cache_edit import _recompute_normals_cpu
                            vertices = np.concatenate([b.verts for b in group])
                            normals = np.concatenate([_recompute_normals_cpu(b.verts, b.tris.reshape(-1)) for b in group])
                        in_place_updates.append((root + "/" + kind, vertices, normals))
                continue

            for fat_body, fast_solver in fast_fat:
                if any(fat_body is b for b in group):
                    fat_body.verts = fast_solver.preview_buffers(fat_body.tris)[0].numpy()
            layer = Sdf.Layer.CreateAnonymous(f"anatomy_{kind}.usdc")
            preview = Usd.Stage.Open(layer)
            _copy_stage_metrics(preview, self.current_usd_stage)
            material = UsdShade.Material.Define(preview, root + "/" + kind + "Material")
            shader = UsdShade.Shader.Define(preview, str(material.GetPath()) + "/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colors[kind]))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            points, indices, offset = [], [], 0
            for body in group:
                points.append(np.asarray(body.verts, dtype=np.float32))
                indices.append(np.asarray(body.tris, dtype=np.int32).reshape(-1) + offset)
                offset += len(body.verts)
            mesh = UsdGeom.Mesh.Define(preview, root + "/" + kind)
            from cache_edit import _recompute_normals_cpu
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.concatenate(points)))
            normals = np.concatenate([_recompute_normals_cpu(b.verts, b.tris.reshape(-1)) for b in group])
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            faces = np.concatenate(indices)
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces) // 3, 3, dtype=np.int32)))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

            fd, path = tempfile.mkstemp(prefix=f"sublayer-anatomy-{kind}-", suffix=".usdc")
            os.close(fd)
            layer.Export(path)
            if existing is not None:
                if existing.get("handle") is not None:
                    ovstage.population.remove_usd(self.stage, existing["handle"])
                if existing.get("path") and os.path.isfile(existing["path"]):
                    self._delete_snapshot(existing["path"])
            handle = ovstage.population.add_usd_reference(self.stage, path, "/")
            refs[kind] = {"stage_key": stage_key, "sig": kind_sig, "handle": handle, "path": path}
            pop_changed = True

        # 2. Fast ~500-byte visibility overlay for toggled-off loaded kinds & hidden target skin!
        hidden_kinds = tuple(sorted(k for k in refs.keys() if k not in enabled or not bodies_by_kind.get(k)))
        vis_sig = (stage_key, hidden_kinds, target_paths)
        old_vis = getattr(self, "_anatomy_vis_overlay", None)
        if (old_vis is None and (hidden_kinds or target_paths)) or (old_vis is not None and old_vis[0] != vis_sig):
            if old_vis is not None:
                if old_vis[0][0] == stage_key and old_vis[1] is not None:
                    ovstage.population.remove_usd(self.stage, old_vis[1])
                if old_vis[2] and os.path.isfile(old_vis[2]):
                    self._delete_snapshot(old_vis[2])
            if hidden_kinds or target_paths:
                v_layer = Sdf.Layer.CreateAnonymous("anatomy_vis.usdc")
                v_stage = Usd.Stage.Open(v_layer)
                _copy_stage_metrics(v_stage, self.current_usd_stage)
                for hk in hidden_kinds:
                    UsdGeom.Imageable(v_stage.OverridePrim(root + "/" + hk)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                for tp in target_paths:
                    UsdGeom.Imageable(v_stage.OverridePrim(tp)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
                fd, v_path = tempfile.mkstemp(prefix="sublayer-anatomy-vis-", suffix=".usdc")
                os.close(fd)
                v_layer.Export(v_path)
                v_handle = ovstage.population.add_usd_reference(self.stage, v_path, "/")
                self._anatomy_vis_overlay = (vis_sig, v_handle, v_path)
            else:
                self._anatomy_vis_overlay = None
            pop_changed = True

        if pop_changed:
            self.ordinal += 1
            ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
            self._viewport_camera_dirty = True
            self._write_viewport_resolution()
            self.stage.compute_hierarchy(self.ordinal, self.ordinal, model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL)
            self.stage.advance_write_floor(self.ordinal).wait()
            if in_place_updates:
                self._write_mesh_points_and_normals_to_ovstage(in_place_updates)
            self._sync_live_points_to_ovstage(float(request.get("frame", 0)))
            return True
        if in_place_updates:
            self._write_mesh_points_and_normals_to_ovstage(in_place_updates)
            return True
        return False

    def _composite_ecorche_overlay(self, pixels, ecorche_vis, width: int, height: int, request, graph=None):
        """Draw color-coded wireframe/point overlays for skull/bones, muscles, fat pads, and cartilage."""
        if not isinstance(ecorche_vis, dict) or not any(ecorche_vis.values()):
            return pixels
        if not hasattr(self, "last_camera_basis") or not isinstance(self.last_camera_basis, dict):
            return pixels
        try:
            import numpy as np
            from ecorche_scene import build_procedural_ecorche, load_external_ecorche

            sessions, cfg = self._active_anatomy_sessions(request, graph)
            if not sessions:
                return pixels

            cb = self.last_camera_basis
            origin = np.asarray(cb["origin"], dtype=np.float32)
            fwd = np.asarray(cb["forward"], dtype=np.float32)
            right = np.asarray(cb["right"], dtype=np.float32)
            up = np.asarray(cb["up"], dtype=np.float32)
            aspect = float(width) / max(float(height), 1.0)
            is_ortho = bool(cb.get("orthographic", cb.get("is_ortho", False)))
            ortho_hh = max(float(cb.get("ortho_half_height", 1.0)), 1e-4)
            tan_hf = max(float(cb.get("tan_half_fov", 0.4142)), 1e-4)

            def _project(pts_w):
                rel = pts_w - origin[None, :]
                z = rel @ fwd
                in_f = z > 1e-4
                if is_ortho:
                    nx_p = (rel @ right) / (ortho_hh * aspect)
                    ny_p = (rel @ up) / ortho_hh
                else:
                    sz = np.where(in_f, z, 1.0)
                    nx_p = (rel @ right) / (sz * tan_hf * aspect)
                    ny_p = (rel @ up) / (sz * tan_hf)
                sx = np.round((0.5 + 0.5 * nx_p) * (width - 1)).astype(np.int32)
                sy = np.round((0.5 - 0.5 * ny_p) * (height - 1)).astype(np.int32)
                vis = in_f & (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
                return sx, sy, vis

            out = pixels.copy()
            kind_colors = {
                "bone": (240, 236, 215, 0.85),
                "muscle": (225, 65, 65, 0.78),
                "fat": (245, 200, 55, 0.78),
                "cartilage": (55, 220, 230, 0.85),
            }

            def _draw_wire_edges(verts_w, tris, rgb, alpha):
                sx, sy, vis = _project(verts_w)
                if not np.any(vis):
                    return
                e0 = tris[:, [0, 1]]
                e1 = tris[:, [1, 2]]
                e2 = tris[:, [2, 0]]
                edges = np.concatenate((e0, e1, e2), axis=0)
                ok = vis[edges[:, 0]] & vis[edges[:, 1]]
                edges = edges[ok]
                if len(edges) == 0:
                    return
                if len(edges) > 600:
                    edges = edges[::max(1, len(edges) // 600)]
                x0, y0 = sx[edges[:, 0]], sy[edges[:, 0]]
                x1, y1 = sx[edges[:, 1]], sy[edges[:, 1]]
                steps = np.linspace(0.0, 1.0, 12, dtype=np.float32)[None, :]
                px = np.clip(np.round(x0[:, None] * (1.0 - steps) + x1[:, None] * steps).astype(np.int32), 0, width - 1).ravel()
                py = np.clip(np.round(y0[:, None] * (1.0 - steps) + y1[:, None] * steps).astype(np.int32), 0, height - 1).ravel()
                c_vec = np.array(rgb, dtype=np.float32)
                out[py, px, :3] = np.clip(out[py, px, :3].astype(np.float32) * (1.0 - alpha) + c_vec * alpha, 0, 255).astype(np.uint8)

            for sess in sessions:
                atlas = sess.anatomy_atlas
                path, offset, scale = sess._ecorche_settings(cfg)
                nt = getattr(sess, "newton_tissue", None)
                bodies = getattr(nt, "ecorche_bodies", None) if nt is not None else None
                if not bodies:
                    bodies = getattr(sess, "_cached_ecorche_bodies", None)
                    if not bodies:
                        bodies = (load_external_ecorche(path, atlas, offset=offset, scale_xyz=scale)
                                  if path else build_procedural_ecorche(atlas))
                        sess._cached_ecorche_bodies = bodies
                for b in bodies:
                    if ecorche_vis.get(b.kind) and b.kind in kind_colors:
                        r, g, bl, al = kind_colors[b.kind]
                        _draw_wire_edges(b.verts, b.tris, (r, g, bl), al)
                if ecorche_vis.get("cartilage") and not any(b.kind == "cartilage" for b in bodies):
                    cartilage = getattr(atlas, "cartilage", None)
                    if cartilage is not None:
                        sx, sy, vis = _project(sess.pos_world[cartilage > 0.15].astype(np.float32))
                        px, py = sx[vis], sy[vis]
                        color = np.array((55, 220, 230), dtype=np.float32)
                        for oy in (-1, 0, 1):
                            for ox in (-1, 0, 1):
                                qx = np.clip(px + ox, 0, width - 1)
                                qy = np.clip(py + oy, 0, height - 1)
                                out[qy, qx, :3] = np.clip(out[qy, qx, :3] * 0.35 + color * 0.65, 0, 255).astype(np.uint8)
            return out
        except Exception as exc:
            sys.stderr.write(f"Anatomy overlay failed: {exc}\n")
            return pixels

    def _composite_anatomy_hover_overlay(self, pixels, tool_name, hnx, hny, width, height, *, request, graph=None, mirror=False, use_locked_hit=False):
        """Composite a translucent highlight of the anatomical compartment under (hnx, hny) or locked stroke hit."""
        if tool_name not in ("muscle", "fat", "bone", "cartilage", "skinStretch"):
            return pixels
        basis = getattr(self, "last_camera_basis", None)
        if basis is None or self.current_usd_stage is None:
            return pixels
        if not use_locked_hit and not (0.0 <= hnx <= 1.0 and 0.0 <= hny <= 1.0):
            return pixels
        try:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            import anatomy_brush as _ab
            sessions, _ = self._active_anatomy_sessions(request, graph)
            if not sessions:
                return pixels
            origin = np.asarray(basis["origin"], dtype=np.float32)
            fwd = np.asarray(basis["forward"], dtype=np.float32)
            right = np.asarray(basis["right"], dtype=np.float32)
            up = np.asarray(basis["up"], dtype=np.float32)
            tan_hf = max(1.0e-5, float(basis["tan_half_fov"]))
            aspect = max(1.0e-5, float(basis["aspect"]))
            is_ortho = bool(basis.get("orthographic"))
            ortho_hh = max(1.0e-5, float(basis.get("ortho_half_height", 1.0)))

            sess = None
            hit_pt = None
            pts_w = z = in_front = sx = sy = None
            best_z = float("inf")
            for cand in sessions:
                c_pts = cand.pos_world
                c_rel = c_pts - origin
                c_z = c_rel @ fwd
                c_in_front = c_z > 1.0e-4
                if not np.any(c_in_front):
                    continue
                if is_ortho:
                    c_nx = (c_rel @ right) / (ortho_hh * aspect)
                    c_ny = (c_rel @ up) / ortho_hh
                else:
                    c_sz = np.where(c_in_front, c_z, 1.0)
                    c_nx = (c_rel @ right) / (c_sz * tan_hf * aspect)
                    c_ny = (c_rel @ up) / (c_sz * tan_hf)
                c_sx = 0.5 + 0.5 * c_nx
                c_sy = 0.5 - 0.5 * c_ny
                if use_locked_hit:
                    c_hit = getattr(cand, "stroke_hit_rest", None)
                    if c_hit is None:
                        c_hit = getattr(cand, "stroke_hit_pos", None)
                    if c_hit is not None and (getattr(cand, "_anatomy_scrub_active", False) or sess is None):
                        sess, hit_pt = cand, c_hit
                        pts_w, z, in_front, sx, sy = c_pts, c_z, c_in_front, c_sx, c_sy
                        if getattr(cand, "_anatomy_scrub_active", False):
                            break
                else:
                    screen_d2 = np.where(c_in_front, (c_sx - hnx) ** 2 + (c_sy - hny) ** 2, 1e9)
                    near_mask = screen_d2 < (0.025 ** 2)
                    if not np.any(near_mask):
                        continue
                    near_idx = np.flatnonzero(near_mask)
                    hit_idx = int(near_idx[int(np.argmin(c_z[near_idx]))])
                    cand_z = float(c_z[hit_idx])
                    if cand_z < best_z:
                        best_z = cand_z
                        sess = cand
                        hit_pt = cand.anatomy_atlas.rest[hit_idx]
                        pts_w, z, in_front, sx, sy = c_pts, c_z, c_in_front, c_sx, c_sy
            if sess is None or hit_pt is None:
                return pixels

            sess._ensure_fine_adj()
            adj = (sess.adj_offsets, sess.adj_neighbors)
            weights = _ab.compartment_weights(tool_name, sess.anatomy_atlas, hit_pt, adjacency=adj)
            if mirror:
                try:
                    from cache_symmetry import mirror_pairs
                    if getattr(sess, "mirror_geometry", None) is not None:
                        pairs = sess.mirror_geometry[0]
                    else:
                        pairs = getattr(sess, "_cached_mirror_pairs", None)
                        if pairs is None or len(pairs) != len(sess.anatomy_atlas.rest):
                            pairs = mirror_pairs(sess.anatomy_atlas.rest)
                            sess._cached_mirror_pairs = pairs
                    weights = np.maximum(weights, weights[pairs])
                except Exception:
                    pass

            sel = weights > 0.05
            if not np.any(sel):
                return pixels

            # When actively scrubbing right/left, offset the coloured preview dots
            # along surface normals by the accumulated scrub amount so the user sees
            # the expected size change live before mouse release.
            preview_accum = float(getattr(sess, "_anatomy_scrub_accum", 0.0)) if (
                use_locked_hit and getattr(sess, "_anatomy_scrub_active", False)
            ) else 0.0
            if abs(preview_accum) > 1e-4:
                inten_p = float(max(0.1, min(100.0, getattr(sess, "_anatomy_scrub_intensity", 1.0))))
                grav_p = float(max(0.0, getattr(sess, "_anatomy_scrub_gravity", 0.65)))
                g_dir_p = np.asarray(getattr(sess, "_anatomy_scrub_g_dir", (0.0, -1.0, 0.0)), dtype=np.float32)
                if tool_name == "skinStretch":
                    if preview_accum < 0.0:
                        retract = float(np.clip(abs(preview_accum) * 0.25 * inten_p, 0.0, 0.92))
                        preview_pts = pts_w * (1.0 - (retract * weights)[:, None]) + sess.anatomy_atlas.rest * (retract * weights)[:, None]
                    else:
                        stretch_d = float(np.clip(preview_accum * 0.012 * inten_p, 0.0, 0.08))
                        preview_pts = pts_w + (stretch_d * weights)[:, None] * g_dir_p[None, :]
                else:
                    # Exact 1-to-1 physical proxy for the volume delta_g injected into Newton VBD
                    delta_g_p = float(getattr(sess, "_anatomy_scrub_delta_g", np.clip(preview_accum * 0.22 * inten_p, -1.2, 2.2)))
                    outward = (delta_g_p * np.maximum(sess.anatomy_atlas.depth, 0.006) * 0.85 * weights)[:, None] * sess.anatomy_atlas.normals
                    preview_pts = pts_w + outward
                rel_p = preview_pts - origin
                z_p = rel_p @ fwd
                in_front_p = z_p > 1.0e-4
                if is_ortho:
                    nx_p = (rel_p @ right) / (ortho_hh * aspect)
                    ny_p = (rel_p @ up) / ortho_hh
                else:
                    safe_zp = np.where(in_front_p, z_p, 1.0)
                    nx_p = (rel_p @ right) / (safe_zp * tan_hf * aspect)
                    ny_p = (rel_p @ up) / (safe_zp * tan_hf)
                sx_p = 0.5 + 0.5 * nx_p
                sy_p = 0.5 - 0.5 * ny_p
                in_view = sel & in_front_p & (nx_p >= -1.02) & (nx_p <= 1.02) & (ny_p >= -1.02) & (ny_p <= 1.02)
            else:
                sx_p, sy_p = sx, sy
                in_view = sel & in_front & (nx_all >= -1.02) & (nx_all <= 1.02) & (ny_all >= -1.02) & (ny_all <= 1.02)
            if not np.any(in_view):
                return pixels

            px = np.clip(np.round(sx_p[in_view] * (width - 1)).astype(np.int32), 0, width - 1)
            py = np.clip(np.round(sy_p[in_view] * (height - 1)).astype(np.int32), 0, height - 1)
            mask_buf = np.zeros((height, width), dtype=np.float32)
            np.maximum.at(mask_buf, (py, px), weights[in_view])

            # Crisp 3x3 coloured dots during scrub preview, 5x5 on idle hover
            dil_passes = 1 if abs(preview_accum) > 1e-4 else 2
            for _ in range(dil_passes):
                dil = mask_buf.copy()
                dil[1:, :] = np.maximum(dil[1:, :], mask_buf[:-1, :])
                dil[:-1, :] = np.maximum(dil[:-1, :], mask_buf[1:, :])
                dil2 = dil.copy()
                dil2[:, 1:] = np.maximum(dil2[:, 1:], dil[:, :-1])
                dil2[:, :-1] = np.maximum(dil2[:, :-1], dil[:, 1:])
                mask_buf = dil2

            tints = {
                "muscle": np.array([244.0, 114.0, 102.0], dtype=np.float32),
                "fat": np.array([250.0, 204.0, 80.0], dtype=np.float32),
                "bone": np.array([210.0, 220.0, 255.0], dtype=np.float32),
                "cartilage": np.array([45.0, 212.0, 191.0], dtype=np.float32),
                "skinStretch": np.array([244.0, 168.0, 212.0], dtype=np.float32),
            }
            tint = tints.get(tool_name, tints["fat"])
            out = pixels.copy()
            alpha = (mask_buf * 0.42)[:, :, None]
            rgb = out[:, :, :3].astype(np.float32)
            out[:, :, :3] = np.clip(rgb * (1.0 - alpha) + tint * alpha, 0.0, 255.0).astype(np.uint8)
            return out
        except Exception:
            return pixels

    def _matches_pending_cache_commit(self, prev_graph, next_graph, scene_suffix):
        pending = getattr(self, "pending_cache_commit", None)
        if not pending or not isinstance(prev_graph, dict) or not isinstance(next_graph, dict):
            return False
        ctid, exp_deltas, exp_masks, exp_suffix = pending
        if exp_suffix != scene_suffix:
            return False
        if {k: v for k, v in prev_graph.items() if k != "nodes"} != {
            k: v for k, v in next_graph.items() if k != "nodes"
        }:
            return False
        prev_nodes = prev_graph.get("nodes") or []
        next_nodes = next_graph.get("nodes") or []
        if len(prev_nodes) != len(next_nodes):
            return False
        diff_pair = None
        for pn, nn in zip(prev_nodes, next_nodes):
            if pn == nn:
                continue
            if diff_pair is not None:
                return False
            diff_pair = (pn, nn)
        if diff_pair is None:
            return False
        pn, nn = diff_pair
        if nn.get("id") != ctid or nn.get("operation") != "cache_edit":
            return False
        pn_copy = dict(pn)
        nn_copy = dict(nn)
        prev_ce = pn_copy.pop("cacheEdit", None) or {}
        next_ce = nn_copy.pop("cacheEdit", None) or {}
        if pn_copy != nn_copy:
            return False
        for k in ("targetQuery", "simEnabled", "simCacheVersion", "temporalSmoothFrames", "temporalSmoothStrength"):
            if prev_ce.get(k) != next_ce.get(k):
                return False
        next_masks = next_ce.get("maskWeights") or {}
        if next_masks != (exp_masks or {}):
            return False
        next_layers = next_ce.get("layers") or []
        active_id = next_ce.get("activeLayerId") or ""
        active_layer = next((l for l in next_layers if isinstance(l, dict) and l.get("id") == active_id), None)
        if active_layer is None and next_layers:
            active_layer = next_layers[0]
        actual_deltas = (active_layer.get("deltas") if isinstance(active_layer, dict) else None) or {}
        return actual_deltas == (exp_deltas or {})

    def _try_fast_cache_edit_delta(self, prev_graph, next_graph, sample_frame):
        """Update Mesh.points in-place on live ovstage when only Cache Sculptor settings change.

        Avoids 100MB stage.Flatten(), .usdc disk export, and full ovstage repopulation (~15-20s -> ~1.2s).
        """
        if not isinstance(prev_graph, dict) or not isinstance(next_graph, dict):
            return False
        if {k: v for k, v in prev_graph.items() if k != "nodes"} != {
            k: v for k, v in next_graph.items() if k != "nodes"
        }:
            return False
        prev_nodes = prev_graph.get("nodes") or []
        next_nodes = next_graph.get("nodes") or []
        if len(prev_nodes) != len(next_nodes):
            return False
        diff_pair = None
        for pn, nn in zip(prev_nodes, next_nodes):
            if pn == nn:
                continue
            if diff_pair is not None:
                return False
            diff_pair = (pn, nn)
        if diff_pair is None:
            return False
        pn, nn = diff_pair
        if nn.get("operation") != "cache_edit":
            return False
        pn_copy = dict(pn)
        nn_copy = dict(nn)
        prev_ce = pn_copy.pop("cacheEdit", None) or {}
        next_ce = nn_copy.pop("cacheEdit", None) or {}
        if pn_copy != nn_copy:
            return False
        # If targetQuery changed, new meshes may need de-instancing in ovstage -> full rebuild
        if (prev_ce.get("targetQuery") or "") != (next_ce.get("targetQuery") or ""):
            return False
        try:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            import cache_edit as _ce

            # If simCacheVersion changed (e.g. user clicked Clear Cache), drop live sim cache
            cache_ver_changed = (prev_ce.get("simCacheVersion", 0) or 0) != (next_ce.get("simCacheVersion", 0) or 0)
            if cache_ver_changed:
                _ce.clear_cloth_sim_cache()

            # If ONLY simulation solver parameters or pin maskWeights changed,
            # skip recompiling the USD graph entirely (<1 ms). The new parameters take effect on next Simulate press.
            non_sim_keys = (
                "targetQuery",
                "layers",
                "temporalSmoothFrames",
                "temporalSmoothStrength",
                "simCacheVersion",
                "simEnabled",
            )
            if not cache_ver_changed and all(prev_ce.get(k) == next_ce.get(k) for k in non_sim_keys):
                if prev_ce.get("maskWeights") != next_ce.get("maskWeights"):
                    _ce._CACHE_SESSIONS.clear()
                return True

            stage, graph_stages, graph_stats = usd_graph.compile_graph(next_graph, frame=sample_frame)

            target_q = str(next_ce.get("targetQuery") or "")
            tc = Usd.TimeCode(sample_frame)
            skel_ctx = _ce._build_skel_context(stage)
            updates = []
            skinned_skels = set()
            restore_skinning = False
            for prim in stage.Traverse():
                if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Mesh):
                    continue
                pp = str(prim.GetPath())
                if not _ce._mesh_query_matches(pp, target_q):
                    continue
                previous = self.current_usd_stage.GetPrimAtPath(pp) if self.current_usd_stage is not None else None
                if previous and previous.GetCustomDataByKey(_ce._CLOTH_SKIN_BAKED):
                    restore_skinning |= not bool(prim.GetCustomDataByKey(_ce._CLOTH_SKIN_BAKED))
                pa = UsdGeom.Mesh(prim).GetPointsAttr()
                if not pa:
                    continue
                binding = skel_ctx.get(pp)
                if binding is not None and binding[0].HasJointInfluences() and not prim.GetCustomDataByKey(_ce._CLOTH_SKIN_BAKED):
                    skinned_skels.add(str(binding[1].GetPrim().GetPath()))
                    continue
                pts = pa.Get(tc if pa.GetNumTimeSamples() > 0 else Usd.TimeCode.Default())
                if pts is not None and len(pts) > 0:
                    updates.append((pp, np.ascontiguousarray(pts, dtype=np.float32)))
            if not updates and not skinned_skels:
                return False
            if updates:
                self._write_hair_points_to_ovstage(updates)
            self._invalidate_stage_pool_entries()
            _ce._CACHE_SESSIONS.clear()
            self.current_usd_stage = stage
            self.graph_stages = graph_stages
            self.graph_stats = graph_stats
            if restore_skinning or skinned_skels:
                bindings = self._cache_stage_skel_bindings(stage, sample_frame)
                targets = list(bindings) if restore_skinning else [s for s in skinned_skels if s in bindings]
                if targets:
                    self._apply_live_pose_to_ovstage(targets, sample_frame)
            return True
        except Exception as err:
            sys.stderr.write(f"Ovrtx fast cache_edit delta failed; rebuilding scene: {err}\n")
            return False

    def _try_fast_hair_delta(self, prev_graph, next_graph, sample_frame, editable_hair_id):
        """Update BasisCurves.points in-place on the live ovstage when only Hair sim settings change."""
        if not isinstance(prev_graph, dict) or not isinstance(next_graph, dict):
            return False
        if {k: v for k, v in prev_graph.items() if k != "nodes"} != {
            k: v for k, v in next_graph.items() if k != "nodes"
        }:
            return False
        prev_nodes = prev_graph.get("nodes") or []
        next_nodes = next_graph.get("nodes") or []
        if len(prev_nodes) != len(next_nodes):
            return False
        diff_pair = None
        for pn, nn in zip(prev_nodes, next_nodes):
            if pn == nn:
                continue
            if diff_pair is not None:
                return False
            diff_pair = (pn, nn)
        if diff_pair is None:
            return False
        pn, nn = diff_pair
        if nn.get("operation") != "hair":
            return False
        pn_copy = dict(pn)
        nn_copy = dict(nn)
        # A points-only update cannot add or remove generated child prims.
        if usd_graph.has_guided_strands(prev_graph) or usd_graph.has_guided_strands(next_graph):
            return False
        prev_hair = pn_copy.pop("hair", None) or {}
        next_hair = nn_copy.pop("hair", None) or {}
        if pn_copy != nn_copy:
            return False
        # Spline edits can create/remove curves, change widths and bindings, or
        # move them to a different groom scope. A points-only upload cannot
        # populate those prims when the facial overlay declined the change.
        for spline_key in ("eyebrow", "eyelash", "hairLocks", "surfaceBindings", "surfaceMeshPath"):
            if prev_hair.get(spline_key) != next_hair.get(spline_key):
                return False
        for width_key in ("widthMode", "width", "taper", "rootScale"):
            if prev_hair.get(width_key) != next_hair.get(width_key):
                return False
        for gd in (prev_hair.get("groomDeltas"), next_hair.get("groomDeltas")):
            if isinstance(gd, dict) and any(isinstance(v, dict) and v.get("countsZB64") for v in gd.values()):
                return False
        try:
            stage, graph_stages, graph_stats = usd_graph.compile_graph(
                next_graph, frame=sample_frame, interactive_hair=editable_hair_id is not None,
            )
            preview = usd_graph.open_hair_preview_stage(stage, next_graph)
            if preview != stage:
                graph_stages.append(stage)
                stage = preview
            tc = Usd.TimeCode(sample_frame)
            updates = []
            for prim in stage.Traverse():
                if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.BasisCurves):
                    continue
                pts = UsdGeom.BasisCurves(prim).GetPointsAttr().Get(tc)
                if not pts or len(pts) == 0:
                    continue
                pts_np = np.ascontiguousarray(np.asarray(pts, dtype=np.float32))
                updates.append((str(prim.GetPath()), pts_np))
            if not updates:
                return False
            self._write_hair_points_to_ovstage(updates)
            self.live_groom_modified = True
            self.current_usd_stage = stage
            self.graph_stages = graph_stages
            self.graph_stats = graph_stats
            return True
        except Exception as error:
            sys.stderr.write(f"Ovrtx incremental hair update failed; rebuilding scene: {error}\n")
            return False

    @staticmethod
    def _extract_mesh_tris(mesh_prim, tc):
        mesh = UsdGeom.Mesh(mesh_prim)
        fvc_vt = mesh.GetFaceVertexCountsAttr().Get(tc)
        fvi_vt = mesh.GetFaceVertexIndicesAttr().Get(tc)
        if not fvc_vt or not fvi_vt:
            return None
        counts = np.asarray(fvc_vt, dtype=np.int64)
        indices = np.asarray(fvi_vt, dtype=np.int64)
        if np.all(counts == 3):
            tris = indices.reshape(-1, 3)
        elif np.all(counts == 4):
            quads = indices.reshape(-1, 4)
            tris = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
        else:
            tri_list = []
            off = 0
            for c in counts:
                if c >= 3:
                    i0 = indices[off]
                    for k in range(1, c - 1):
                        tri_list.append((i0, indices[off + k], indices[off + k + 1]))
                off += c
            if not tri_list:
                return None
            tris = np.asarray(tri_list, dtype=np.int64)
        left_handed = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        return (tris, left_handed)

    @staticmethod
    def _compute_smooth_vertex_normals(pts_vt, topo):
        if topo is None:
            return None
        from pxr import Vt
        tris, left_handed = topo
        pts = np.asarray(pts_vt, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] == 0:
            return None
        p0 = pts[tris[:, 0]]
        p1 = pts[tris[:, 1]]
        p2 = pts[tris[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        if left_handed:
            fn = -fn
        nrm = np.zeros_like(pts, dtype=np.float32)
        np.add.at(nrm, tris[:, 0], fn)
        np.add.at(nrm, tris[:, 1], fn)
        np.add.at(nrm, tris[:, 2], fn)
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        safe = np.where(lens > 1e-8, lens, 1.0)
        nrm = np.where(lens > 1e-8, nrm / safe, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        return Vt.Vec3fArray.FromNumpy(nrm)

    def _cache_stage_skel_bindings(self, stage, sample_frame):
        from pxr import UsdSkel
        tc = Usd.TimeCode(sample_frame)
        sc = UsdSkel.Cache()
        bindings_by_skel = {}

        def _collect_root(root_prim):
            sr = UsdSkel.Root(root_prim)
            sc.Populate(sr, Usd.PrimDefaultPredicate)
            for b in sc.ComputeSkelBindings(sr, Usd.PrimDefaultPredicate):
                skel = b.GetSkeleton()
                sq = sc.GetSkelQuery(skel)
                meshes = []
                for skq in b.GetSkinningTargets():
                    mp = skq.GetPrim()
                    if mp and mp.IsValid() and mp.IsA(UsdGeom.Mesh):
                        rest_pts = UsdGeom.Mesh(mp).GetPointsAttr().Get(tc)
                        if rest_pts is not None and len(rest_pts) > 0:
                            topo = self._extract_mesh_tris(mp, tc)
                            meshes.append((str(mp.GetPath()), skq, rest_pts, topo))
                if sq:
                    bindings_by_skel[str(skel.GetPath())] = (sq, meshes)

        orphan_skels = []
        for p in stage.Traverse():
            if p.IsA(UsdSkel.Root):
                _collect_root(p)
            elif p.IsA(UsdSkel.Skeleton):
                orphan_skels.append(p)

        # Fallback for imported/nested skeletons (e.g. MetaHuman rigs inside imported .sublayer
        # projects) whose parent container is an Xform/Scope rather than a UsdSkel.Root:
        # promote the parent container to UsdSkel.Root on an anonymous session layer so
        # UsdSkel.Cache discovers all bound meshes for live posing & playback.
        uncovered_parents = []
        seen_parents = set()
        for skel_p in orphan_skels:
            if str(skel_p.GetPath()) in bindings_by_skel:
                continue
            parent = skel_p.GetParent()
            if parent and parent.IsValid() and not parent.IsPseudoRoot():
                p_str = str(parent.GetPath())
                if p_str not in seen_parents:
                    seen_parents.add(p_str)
                    uncovered_parents.append(parent)
        if uncovered_parents:
            fix_layer = Sdf.Layer.CreateAnonymous("ovrtx_orphan_skelroot.usda")
            stage.GetSessionLayer().subLayerPaths.insert(0, fix_layer.identifier)
            if isinstance(getattr(self, "graph_stages", None), list):
                self.graph_stages.append(fix_layer)
            with Usd.EditContext(stage, fix_layer):
                for parent in uncovered_parents:
                    UsdSkel.Root.Define(stage, parent.GetPath())
            for parent in uncovered_parents:
                rp = stage.GetPrimAtPath(parent.GetPath())
                if rp and rp.IsValid() and rp.IsA(UsdSkel.Root):
                    _collect_root(rp)

        self._ovrtx_skel_cache = sc
        self._ovrtx_skel_bindings = bindings_by_skel
        return bindings_by_skel

    def _bake_stage_skel_for_ovstage(self, stage, sample_frame):
        from pxr import UsdSkel
        bindings_by_skel = self._cache_stage_skel_bindings(stage, sample_frame)
        if not bindings_by_skel:
            return None
        skinned = self._compute_skinned_points_map(stage, sample_frame, bindings_by_skel)
        bake_layer = Sdf.Layer.CreateAnonymous("ovrtx_pose_flatten_bake.usda")
        sess = stage.GetSessionLayer()
        sess.subLayerPaths.insert(0, bake_layer.identifier)
        self._initial_pose_points = []
        with Usd.EditContext(stage, bake_layer):
            for mpath_str, (pts, nrm) in skinned.items():
                self._initial_pose_points.append((mpath_str, pts, nrm))
                over_m = stage.OverridePrim(Sdf.Path(mpath_str))
                mesh_api = UsdGeom.Mesh(over_m)
                mesh_api.CreatePointsAttr().Set(pts)
                if nrm is not None:
                    mesh_api.CreateNormalsAttr().Set(nrm)
                    mesh_api.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                UsdSkel.BindingAPI(over_m).CreateSkeletonRel().SetTargets([])
        return bake_layer

    def _strip_skel_from_flat(self, flat):
        for mpath_str, _pts, _normals in self._initial_pose_points:
            ps = flat.GetPrimAtPath(mpath_str)
            if not ps:
                continue
            for prop_name in list(ps.properties.keys()):
                if prop_name in ("points", "normals", "primvars:normals") or prop_name.startswith("skel:") or prop_name.startswith("primvars:skel:"):
                    del ps.properties[prop_name]
            api = ps.GetInfo("apiSchemas")
            if api:
                items = [t for t in api.GetAddedOrExplicitItems() if t != "SkelBindingAPI"]
                new_op = Sdf.TokenListOp()
                new_op.explicitItems = items
                ps.SetInfo("apiSchemas", new_op)
        def _clear_skel_roots(prim_spec):
            if prim_spec.typeName == "SkelRoot":
                prim_spec.typeName = "Xform"
            for child in prim_spec.nameChildren.values():
                _clear_skel_roots(child)
        for root_prim in flat.rootPrims.values():
            _clear_skel_roots(root_prim)

    def _swap_pose_overlay(self, updates, apply_changes=True):
        ov_layer = Sdf.Layer.CreateAnonymous("ovrtx_pose_overlay.usdc")
        _pose_ov_stage = Usd.Stage.Open(ov_layer)
        _copy_stage_metrics(_pose_ov_stage, getattr(self, "current_usd_stage", None))
        for item in updates:
            mpath_str, pts_vt = item[0], item[1]
            nrm_vt = item[2] if len(item) > 2 else None
            spec = Sdf.CreatePrimInLayer(ov_layer, Sdf.Path(mpath_str))
            spec.specifier = Sdf.SpecifierOver
            attr = Sdf.AttributeSpec(spec, "points", Sdf.ValueTypeNames.Point3fArray)
            attr.default = pts_vt
            if nrm_vt is not None:
                nattr = Sdf.AttributeSpec(spec, "normals", Sdf.ValueTypeNames.Normal3fArray)
                nattr.default = nrm_vt
                nattr.SetInfo("interpolation", UsdGeom.Tokens.vertex)
        scratch_dir = os.path.dirname(self.temp_usd_path) if self.temp_usd_path else (
            os.environ.get("ORCHFLOW_OVRTX_SCRATCH") or os.path.join(tempfile.gettempdir(), "orchflow_ovrtx_scratch")
        )
        os.makedirs(scratch_dir, exist_ok=True)
        seq = getattr(self, "_pose_overlay_seq", 0) + 1
        self._pose_overlay_seq = seq
        new_path = os.path.join(scratch_dir, f"orchflow_ovrtx_pose_{seq}_{uuid.uuid4().hex[:8]}.usdc")
        ov_layer.Export(new_path)
        prev_handle = getattr(self, "_pose_overlay_handle", None)
        prev_path = getattr(self, "_pose_overlay_path", None)
        if prev_handle is not None:
            ovstage.population.remove_usd(self.stage, prev_handle)
            self._pose_overlay_handle = None
        self._pose_overlay_handle = ovstage.population.add_usd_reference(self.stage, new_path, "/")
        self._pose_overlay_path = new_path
        if prev_path and prev_path != new_path and os.path.isfile(prev_path):
            try:
                os.remove(prev_path)
            except OSError:
                pass
        if apply_changes:
            self.ordinal += 1
            ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
            self._viewport_camera_dirty = True
            self._write_viewport_resolution()
            self.stage.compute_hierarchy(
                self.ordinal,
                self.ordinal,
                model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
            )
            self.stage.advance_write_floor(self.ordinal).wait()
            self._pt_spp_at_one = True
            self._pt_max_bounces = 8
            self._pt_stall_count = 0

    def _apply_live_pose_to_ovstage(self, skel_paths, sample_frame):
        bindings = getattr(self, "_ovrtx_skel_bindings", None)
        if not bindings and self.current_usd_stage is not None:
            bindings = self._cache_stage_skel_bindings(self.current_usd_stage, sample_frame)
        if not bindings or self.stage is None:
            return False
        selected = {path: bindings[path] for path in skel_paths if path in bindings}
        updates = [(path, pts, normals) for path, (pts, normals) in self._compute_skinned_points_map(
            self.current_usd_stage, sample_frame, selected,
        ).items()]
        if updates:
            # Write skinned mesh points & normals directly in-memory to ovstage via write_attribute.
            # Avoids _swap_pose_overlay / apply_usd_changes which triggers a 15-40s RTX shader recompile.
            self._write_mesh_points_and_normals_to_ovstage(updates)
        # The pose fast path bypasses graph evaluation; update attached curves
        # from their saved bind frames alongside the skinned meshes.
        hair_updates = usd_graph.update_surface_bound_hair(self.current_usd_stage, sample_frame)
        self._write_hair_points_to_ovstage(hair_updates)
        return True

    def _sync_hybrid_clay_overlay(self, want_clay, render_mode="pathTracing", target_spp=512):
        if self.stage is None or not self.temp_usd_path:
            return
        same_stage = getattr(self, "_hybrid_clay_stage", None) is self.stage
        cache_key = (self.temp_usd_path, getattr(self, "overlay_path", None))
        cur = bool(getattr(self, "_hybrid_clay_active", False)) and same_stage
        if bool(want_clay) == cur and (not want_clay or getattr(self, "_hybrid_clay_cache_key", None) == cache_key):
            return

        if not want_clay:
            self._hybrid_clay_active = False
            self._hybrid_clay_stage = self.stage
            self._replay_viewport_snapshot(getattr(self, "overlay_path", None), getattr(self, "_population_sample", 0.0))
            if render_mode == "pathTracing":
                self._write_pt_samples_per_pixel(target_spp)
            else:
                self._pt_spp_at_one = False
            self._pt_max_bounces = 8
            self._pt_stall_count = 0
            return

        from pxr import UsdShade

        cached_path = getattr(self, "_hybrid_clay_path", None)
        if getattr(self, "_hybrid_clay_cache_key", None) != cache_key or not cached_path or not os.path.isfile(cached_path):
            # Build a flat source view of current materials (base snapshot + any live material delta)
            if getattr(self, "overlay_path", None) and os.path.isfile(self.overlay_path):
                comp_wrapper = Sdf.Layer.CreateAnonymous("clay-src-wrapper.usda")
                comp_wrapper.subLayerPaths = [self.overlay_path, self.temp_usd_path]
                src_stage = Usd.Stage.Open(comp_wrapper)
                src_layer = src_stage.Flatten()
                src_stage = Usd.Stage.Open(src_layer)
            elif self.base_layer is not None:
                src_layer = self.base_layer
                src_stage = Usd.Stage.Open(src_layer)
            else:
                src_stage = Usd.Stage.Open(self.temp_usd_path)
                src_layer = src_stage.Flatten()
                src_stage = Usd.Stage.Open(src_layer)

            ov_layer = Sdf.Layer.CreateAnonymous()
            tmp_stage = Usd.Stage.Open(ov_layer)
            clay_color = Gf.Vec3f(0.58, 0.56, 0.54)
            clay_mat = UsdShade.Material.Define(tmp_stage, "/Render/HybridClayMaterial")
            clay_shader = UsdShade.Shader.Define(tmp_stage, "/Render/HybridClayMaterial/Surface")
            clay_shader.CreateIdAttr("UsdPreviewSurface")
            clay_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(clay_color)
            clay_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.72)
            clay_shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            clay_mat.CreateSurfaceOutput().ConnectToSource(clay_shader.ConnectableAPI(), "surface")
            UsdGeom.Scope.Define(tmp_stage, "/Render/HybridClayMaterials")

            def _remap_path_list(path_list, old_prefix, new_prefix):
                for list_attr in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
                    items = list(getattr(path_list, list_attr))
                    if any(p.HasPrefix(old_prefix) for p in items):
                        setattr(
                            path_list,
                            list_attr,
                            [p.ReplacePrefix(old_prefix, new_prefix) if p.HasPrefix(old_prefix) else p for p in items],
                        )

            def _force_clay_input(sh, name, type_name, val):
                inp = sh.CreateInput(name, type_name)
                attr_spec = ov_layer.GetAttributeAtPath(inp.GetAttr().GetPath())
                if attr_spec is not None:
                    attr_spec.connectionPathList.ClearEdits()
                inp.Set(val)

            def _has_authored_or_connected(sh, name):
                inp = sh.GetInput(name)
                return bool(inp and (inp.GetAttr().HasAuthoredValue() or inp.HasConnectedSource()))

            color_inputs = ("diffuseColor", "base_color", "diffuse_color_constant", "albedo", "subsurface_color", "coat_color", "sheen_color")
            rough_inputs = ("roughness", "specular_roughness", "reflection_roughness_constant")
            metal_inputs = ("metallic", "metalness", "metallic_constant")
            zero_float_inputs = ("subsurface", "coat", "sheen", "emission", "transmission")
            clear_tex_inputs = ("diffuse_texture", "reflectionroughness_texture", "metallic_texture", "ORM_texture", "ao_texture", "emissive_mask_texture")

            # Clone each Material into /Render/HybridClayMaterials/Clay_<idx> so its entire
            # normal/bump/displacement/opacity shader network stays inside one Material container
            # while albedo/roughness/metallic/SSS connections are stripped cleanly.
            clay_mat_map = {}
            mat_idx = 0
            for prim in src_stage.Traverse():
                if not prim.IsA(UsdShade.Material):
                    continue
                mp = prim.GetPath()
                if mp.HasPrefix(Sdf.Path("/Render")):
                    continue
                cp = Sdf.Path(f"/Render/HybridClayMaterials/Clay_{mat_idx}")
                mat_idx += 1
                if not Sdf.CopySpec(src_layer, mp, ov_layer, cp):
                    continue

                def _remap_visit(spec_path, _mp=mp, _cp=cp):
                    spec = ov_layer.GetObjectAtPath(spec_path)
                    if isinstance(spec, Sdf.AttributeSpec):
                        _remap_path_list(spec.connectionPathList, _mp, _cp)
                    elif isinstance(spec, Sdf.RelationshipSpec):
                        _remap_path_list(spec.targetPathList, _mp, _cp)

                ov_layer.Traverse(cp, _remap_visit)
                clay_prim = tmp_stage.GetPrimAtPath(cp)
                for child in Usd.PrimRange(clay_prim):
                    if not child.IsA(UsdShade.Shader):
                        continue
                    csh = UsdShade.Shader(child)
                    sid = str(csh.GetIdAttr().Get() or "")
                    if sid == "UsdPreviewSurface":
                        _force_clay_input(csh, "diffuseColor", Sdf.ValueTypeNames.Color3f, clay_color)
                        _force_clay_input(csh, "roughness", Sdf.ValueTypeNames.Float, 0.72)
                        _force_clay_input(csh, "metallic", Sdf.ValueTypeNames.Float, 0.0)
                        _force_clay_input(csh, "useSpecularWorkflow", Sdf.ValueTypeNames.Int, 0)
                        if _has_authored_or_connected(csh, "emissiveColor"):
                            _force_clay_input(csh, "emissiveColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.0, 0.0, 0.0))
                    elif sid == "ND_standard_surface_surfaceshader":
                        _force_clay_input(csh, "base", Sdf.ValueTypeNames.Float, 1.0)
                        _force_clay_input(csh, "base_color", Sdf.ValueTypeNames.Color3f, clay_color)
                        _force_clay_input(csh, "specular", Sdf.ValueTypeNames.Float, 0.35)
                        _force_clay_input(csh, "specular_color", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(1.0, 1.0, 1.0))
                        _force_clay_input(csh, "specular_roughness", Sdf.ValueTypeNames.Float, 0.72)
                        _force_clay_input(csh, "metalness", Sdf.ValueTypeNames.Float, 0.0)
                        _force_clay_input(csh, "subsurface", Sdf.ValueTypeNames.Float, 0.0)
                        _force_clay_input(csh, "coat", Sdf.ValueTypeNames.Float, 0.0)
                        _force_clay_input(csh, "sheen", Sdf.ValueTypeNames.Float, 0.0)
                        _force_clay_input(csh, "emission", Sdf.ValueTypeNames.Float, 0.0)
                        _force_clay_input(csh, "transmission", Sdf.ValueTypeNames.Float, 0.0)
                    else:
                        for name in color_inputs:
                            if _has_authored_or_connected(csh, name):
                                _force_clay_input(csh, name, Sdf.ValueTypeNames.Color3f, clay_color)
                        for name in rough_inputs:
                            if _has_authored_or_connected(csh, name):
                                _force_clay_input(csh, name, Sdf.ValueTypeNames.Float, 0.72)
                        for name in metal_inputs:
                            if _has_authored_or_connected(csh, name):
                                _force_clay_input(csh, name, Sdf.ValueTypeNames.Float, 0.0)
                        for name in zero_float_inputs:
                            if _has_authored_or_connected(csh, name):
                                _force_clay_input(csh, name, Sdf.ValueTypeNames.Float, 0.0)
                        for name in clear_tex_inputs:
                            if _has_authored_or_connected(csh, name):
                                _force_clay_input(csh, name, Sdf.ValueTypeNames.Asset, Sdf.AssetPath(""))
                        if _has_authored_or_connected(csh, "enable_emission"):
                            _force_clay_input(csh, "enable_emission", Sdf.ValueTypeNames.Bool, False)
                clay_mat_map[mp] = UsdShade.Material(clay_prim)

            # Bind the cloned normal-preserving clay material (or fallback clay_mat) on every Gprim and Subset
            # in this stronger Local subLayer so it wins LIVRPS precedence over temp_usd_path and overlay_path.
            for prim in src_stage.Traverse():
                if prim.GetPath().HasPrefix(Sdf.Path("/Render")):
                    continue
                if (prim.IsA(UsdGeom.Gprim) and prim.GetTypeName() != "Volume") or prim.IsA(UsdGeom.Subset):
                    bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                    target_clay = clay_mat_map.get(bound.GetPath(), clay_mat) if (bound and bound.GetPrim().IsValid()) else clay_mat
                    over = tmp_stage.OverridePrim(prim.GetPath())
                    api = UsdShade.MaterialBindingAPI.Apply(over)
                    api.Bind(target_clay, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

            scratch_dir = os.path.abspath(
                os.environ.get("ORCHFLOW_OVRTX_SCRATCH") or os.path.join(tempfile.gettempdir(), "orchflow_ovrtx_scratch")
            )
            os.makedirs(scratch_dir, exist_ok=True)
            new_path = os.path.join(scratch_dir, f"orchflow_ovrtx_clay_{uuid.uuid4().hex[:8]}.usdc")
            ov_layer.Export(new_path)
            if cached_path and cached_path != new_path and os.path.isfile(cached_path):
                try:
                    os.remove(cached_path)
                except OSError:
                    pass
            self._hybrid_clay_path = new_path
            self._hybrid_clay_cache_key = cache_key

        self._hybrid_clay_active = True
        self._hybrid_clay_stage = self.stage
        self._replay_viewport_snapshot(getattr(self, "overlay_path", None), getattr(self, "_population_sample", 0.0))
        if render_mode == "pathTracing":
            self._write_pt_samples_per_pixel(target_spp)
        else:
            self._pt_spp_at_one = False
        self._pt_max_bounces = 8
        self._pt_stall_count = 0

    def _write_ovstage_xforms(self, xform_map):
        if not xform_map or self.stage is None:
            return
        self.ordinal += 1
        with ovstage.PathDictionary(self.stage) as paths:
            for cpath, (local_mat, resets) in xform_map.items():
                plist = paths.create_path_list_from_strings([cpath])
                try:
                    query = self.stage.query_from_path_list(plist)
                    self.stage.write_attribute(
                        query,
                        "omni:xform",
                        self.ordinal,
                        np.asarray(local_mat, dtype=np.float64).reshape(1, 4, 4),
                        is_array=False,
                        semantic=ovstage.AttributeSemantic.MATRIX,
                    ).wait()
                    self.stage.write_attribute(
                        query,
                        "omni:resetXformStack",
                        self.ordinal,
                        np.asarray([bool(resets)], dtype=np.bool_),
                        is_array=False,
                        semantic=0,
                    ).wait()
                finally:
                    paths.destroy_path_list(plist)
        self.stage.compute_hierarchy(
            self.ordinal,
            self.ordinal,
            model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
        )
        self.stage.advance_write_floor(self.ordinal).wait()

    def _compute_skinned_points_map(self, stage, sample_frame, bindings=None):
        """Bake skinned meshes into the local space of the RTX mesh prims."""
        from pxr import Vt
        from cache_edit import _CLOTH_SKIN_BAKED
        if stage is None:
            return {}
        if bindings is None:
            bindings = self._cache_stage_skel_bindings(stage, sample_frame)
        if not bindings:
            return {}
        tc = Usd.TimeCode(float(sample_frame))
        xforms = UsdGeom.XformCache(tc)
        out = {}
        for sq, meshes in bindings.values():
            if not meshes:
                continue
            skin_xforms = sq.ComputeSkinningTransforms(tc)
            if not skin_xforms:
                continue
            skeleton_world = xforms.GetLocalToWorldTransform(sq.GetPrim())
            anim_q = sq.GetAnimQuery()
            anim_bs_weights = anim_q.ComputeBlendShapeWeights(tc) if anim_q else None
            has_nonzero_bs = bool(anim_bs_weights and any(abs(float(w)) > 1e-6 for w in anim_bs_weights))
            for mpath_str, skq, rest_pts, topo in meshes:
                prim = stage.GetPrimAtPath(mpath_str)
                if prim and prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED):
                    pts = UsdGeom.Mesh(prim).GetPointsAttr().Get(tc)
                    if pts is not None:
                        out[mpath_str] = (pts, self._compute_smooth_vertex_normals(pts, topo))
                    continue
                mesh_world = xforms.GetLocalToWorldTransform(skq.GetPrim())
                if abs(mesh_world.GetDeterminant()) < 1e-18:
                    continue
                pts = Vt.Vec3fArray(rest_pts)
                if has_nonzero_bs and prim and prim.IsValid():
                    try:
                        bs_mapper = skq.GetBlendShapeMapper()
                        if bs_mapper:
                            local_weights = bs_mapper.Remap(anim_bs_weights)
                            if local_weights and any(abs(float(w)) > 1e-6 for w in local_weights):
                                bs_query = UsdSkel.BlendShapeQuery(UsdSkel.BindingAPI(prim))
                                if bs_query.IsValid():
                                    sub_weights, sub_indices = bs_query.ComputeSubShapeWeights(local_weights)
                                    offsets = bs_query.ComputeSubShapePointOffsets()
                                    pt_indices = bs_query.ComputeBlendShapePointIndices()
                                    bs_query.ComputeDeformedPoints(
                                        sub_weights, sub_indices, pt_indices, offsets, pts
                                    )
                    except Exception:
                        pass
                if skq.ComputeSkinnedPoints(skin_xforms, pts, tc):
                    if skeleton_world != mesh_world:
                        # OpenUSD returns skeleton-space points, while ovstage
                        # retains the mesh's original local-to-world transform.
                        to_mesh = np.asarray(skeleton_world * mesh_world.GetInverse(), dtype=np.float64)
                        local_pts = np.asarray(pts) @ to_mesh[:3, :3] + to_mesh[3, :3]
                        pts = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local_pts, dtype=np.float32))
                    nrm = self._compute_smooth_vertex_normals(pts, topo)
                    out[mpath_str] = (pts, nrm)
        return out

    def _capture_sync_baseline(self, sample_frame, stage_override=None):
        """Record the per-prim baseline of what is currently resident in `self.stage`."""
        target_stage = stage_override if stage_override is not None else self.current_usd_stage
        if target_stage is None or getattr(self, "_sync_engine", None) is None:
            return
        try:
            skinned_full = self._compute_skinned_points_map(
                target_stage, sample_frame, getattr(self, "_ovrtx_skel_bindings", None)
            )
            skinned_pts_only = {k: v[0] for k, v in skinned_full.items()}
            self._sync_engine.capture_baseline(
                target_stage, sample_frame, skinned_points_map=skinned_pts_only
            )
        except Exception as err:
            sys.stderr.write(f"OvstageSyncEngine capture_baseline failed: {err}\n")

    def _write_light_scalars_to_ovstage(self, light_updates):
        """Write scalar light intensity/exposure/color directly in-memory to ovstage."""
        if not light_updates or self.stage is None:
            return
        self.ordinal += 1
        with ovstage.PathDictionary(self.stage) as paths:
            for p_str, scalars in light_updates:
                pl = paths.create_path_list_from_strings([p_str])
                try:
                    q = self.stage.query_from_path_list(pl)
                    for attr_name, val in scalars.items():
                        if isinstance(val, tuple) and len(val) == 3:
                            arr = np.asarray([[val[0], val[1], val[2]]], dtype=np.float32)
                            sem = ovstage.AttributeSemantic.COLOR
                        else:
                            arr = np.asarray([float(val)], dtype=np.float32)
                            sem = 0
                        try:
                            self.stage.write_attribute(q, attr_name, self.ordinal, arr, is_array=False, semantic=sem).wait()
                        except Exception:
                            pass
                finally:
                    paths.destroy_path_list(pl)
        self.stage.advance_write_floor(self.ordinal).wait()

    def _try_unified_stage_diff_sync(
        self,
        next_stage,
        graph,
        request,
        compiled_mx_selections,
        outline_key,
        graph_hash,
        static_scene_key,
        scene_suffix,
        editable_hair_id,
        size_changed,
    ):
        """Apply only the prim-level diff between `next_stage` and the live `ovstage`.

        Returns True when the diff was applied in-place (zero USD flatten, zero RTX
        teardown/repopulation, zero shader compilation). Returns False if structural
        changes (brand-new prims, topology changes, shader network changes) require
        repopulation.
        """
        sync_eng = getattr(self, "_sync_engine", None)
        if (
            sync_eng is None
            or not sync_eng.has_baseline()
            or self.stage is None
            or not self.temp_usd_path
            or request.get("reload")
            or request.get("clearScene")
            or size_changed
            or editable_hair_id is not None
            or self._transform_overlay_layer is not None
        ):
            return False
        try:
            sample = float(request.get("frame", 0))
            phase("checking rig and geometry for scene changes", timeout=180)
            next_bindings = self._cache_stage_skel_bindings(next_stage, sample)
            skinned_full = self._compute_skinned_points_map(next_stage, sample, next_bindings)
            skinned_pts_only = {k: v[0] for k, v in skinned_full.items()}
            diff = sync_eng.compute_diff(next_stage, sample, skinned_points_map=skinned_pts_only)
            if diff.requires_full_repopulate:
                self._last_sync_fallback_reason = f"stage diff requires full rebuild ({diff.reason})"
                return False
            # Separate light-only structural changes (e.g. newly added HDRI DomeLight, Light node,
            # or its parent Xform/Scope container) so they mount incrementally via a tiny delta layer.
            light_structural_paths = []
            point_instancer_paths = []
            container_candidates = []
            non_light_structural = []
            for p_str in diff.structural_paths:
                snap = diff.next_snapshots.get(p_str)
                prev_snap = sync_eng.live_prims.get(p_str)
                tname = snap.type_name if snap is not None else ""
                if tname.endswith("Light"):
                    light_structural_paths.append(p_str)
                elif (
                    tname == "PointInstancer"
                    and prev_snap is not None
                    and prev_snap.type_name == "PointInstancer"
                    and prev_snap.topo_sig.rsplit(":", 1)[-1] == snap.topo_sig.rsplit(":", 1)[-1]
                ):
                    point_instancer_paths.append(p_str)
                elif tname in ("Xform", "Scope", ""):
                    container_candidates.append(p_str)
                else:
                    non_light_structural.append(p_str)
            # Container Xform/Scope prims are incremental if they are pure parents of lights (or empty)
            for c_str in container_candidates:
                prefix = c_str.rstrip("/") + "/"
                if any(nl.startswith(prefix) for nl in non_light_structural):
                    non_light_structural.append(c_str)
                else:
                    light_structural_paths.append(c_str)
            if non_light_structural:
                sample_paths = ", ".join(non_light_structural[:3])
                more = f" (+{len(non_light_structural) - 3} more)" if len(non_light_structural) > 3 else ""
                self._last_sync_fallback_reason = f"{len(non_light_structural)} structural prim(s): {sample_paths}{more}"
                return False
            self._last_sync_fallback_reason = None

            next_using_default_lights = _stage_needs_default_lights(next_stage, graph)
            default_lights_changed = getattr(self, "_last_using_default_lights", None) != next_using_default_lights

            replay_delta = bool(light_structural_paths or point_instancer_paths or diff.material_paths
                                or diff.binding_changed or diff.hide_paths or diff.show_paths
                                or default_lights_changed)
            if replay_delta:
                delta = Sdf.Layer.CreateAnonymous("stage_diff.usda")
                previous = getattr(self, "overlay_path", None)
                if previous:
                    previous_layer = Sdf.Layer.FindOrOpen(previous)
                    if previous_layer is None:
                        return False
                    delta.TransferContent(previous_layer)
                delta_stage = Usd.Stage.Open(delta)

                def _resolve_asset_val(v):
                    if isinstance(v, Sdf.AssetPath):
                        return Sdf.AssetPath(v.resolvedPath) if v.resolvedPath else v
                    if isinstance(v, Sdf.AssetPathArray):
                        return Sdf.AssetPathArray([Sdf.AssetPath(a.resolvedPath) if a.resolvedPath else a for a in v])
                    return v

                for p_str in sorted(light_structural_paths):
                    src_p = next_stage.GetPrimAtPath(p_str)
                    if not src_p or not src_p.IsValid():
                        continue
                    tname = src_p.GetTypeName()
                    dst_p = delta_stage.DefinePrim(p_str, tname if tname else "Xform")
                    for attr in src_p.GetAuthoredAttributes():
                        val = attr.Get(Usd.TimeCode(sample))
                        if val is not None:
                            da = dst_p.CreateAttribute(attr.GetName(), attr.GetTypeName())
                            da.Set(_resolve_asset_val(val))

                for p_str in sorted(point_instancer_paths):
                    src_p = next_stage.GetPrimAtPath(p_str)
                    if not src_p or not src_p.IsValid():
                        continue
                    dst_p = delta_stage.OverridePrim(p_str)
                    for attr_name in ("positions", "orientations", "scales", "protoIndices", "ids", "primvars:displayColor", "primvars:scatterRandom"):
                        sa = src_p.GetAttribute(attr_name)
                        if sa and sa.HasAuthoredValue():
                            val = sa.Get(Usd.TimeCode(sample))
                            if val is not None:
                                da = dst_p.CreateAttribute(attr_name, sa.GetTypeName())
                                interp = sa.GetMetadata("interpolation")
                                if interp:
                                    da.SetMetadata("interpolation", interp)
                                da.Set(val)
                        else:
                            # Block removed primvars (e.g. unticking Color Variation removes displayColor)
                            existing = dst_p.GetAttribute(attr_name)
                            if existing and existing.HasAuthoredValue():
                                existing.Block()
                            elif attr_name == "primvars:displayColor":
                                dst_p.CreateAttribute(attr_name, Sdf.ValueTypeNames.Color3fArray).Block()

                from pxr import UsdShade
                for p_str in sorted(set(diff.material_paths)):
                    src_p = next_stage.GetPrimAtPath(p_str)
                    if not src_p or not src_p.IsValid():
                        continue
                    dst_p = delta_stage.DefinePrim(p_str, src_p.GetTypeName())
                    for attr in src_p.GetAuthoredAttributes():
                        da = dst_p.CreateAttribute(attr.GetName(), attr.GetTypeName())
                        conns = attr.GetConnections()
                        da.SetConnections(conns)
                        if not conns:
                            val = attr.Get(Usd.TimeCode(sample))
                            if val is not None:
                                da.Set(_resolve_asset_val(val))
                for p_str, target_mat in diff.binding_changed:
                    over_p = delta_stage.OverridePrim(p_str)
                    rel = UsdShade.MaterialBindingAPI.Apply(over_p).CreateDirectBindingRel()
                    rel.SetTargets([Sdf.Path(target_mat)] if target_mat else [])

                for paths, visibility in (
                    (diff.hide_paths, UsdGeom.Tokens.invisible),
                    (diff.show_paths, UsdGeom.Tokens.inherited),
                ):
                    for path in sorted(set(paths)):
                        delta_stage.OverridePrim(path).CreateAttribute(
                            "visibility", Sdf.ValueTypeNames.Token, custom=False,
                        ).Set(visibility)
                if default_lights_changed:
                    if next_using_default_lights:
                        _author_default_lights(delta_stage, volume_only=False)
                        for lp in ('/Render/DefaultLights/DomeLight', '/Render/DefaultLights/KeyLight', '/Render/DefaultLights/RimLight'):
                            p_l = delta_stage.GetPrimAtPath(lp)
                            if p_l and p_l.IsValid():
                                p_l.CreateAttribute("visibility", Sdf.ValueTypeNames.Token, custom=False).Set(UsdGeom.Tokens.inherited)
                    else:
                        # Keep /Render/DefaultLights active so ovstage reads the zeroed intensity + invisible overrides
                        # on its child lights (SetActive(False) on the parent Scope prevents ovstage from updating them).
                        delta_stage.OverridePrim(Sdf.Path('/Render/DefaultLights')).SetActive(True)
                        for lp in ('/Render/DefaultLights/DomeLight', '/Render/DefaultLights/KeyLight', '/Render/DefaultLights/RimLight'):
                            p_l = delta_stage.OverridePrim(Sdf.Path(lp))
                            p_l.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
                            p_l.CreateAttribute("visibility", Sdf.ValueTypeNames.Token, custom=False).Set(UsdGeom.Tokens.invisible)
                self._apply_material_delta(delta)
                if default_lights_changed:
                    self._last_using_default_lights = next_using_default_lights

            # Apply PostFX delta if needed
            target_postfx = resolve_graph_postfx(graph)
            prev_postfx = getattr(self, "_last_postfx_cfg", None)
            postfx_changed = prev_postfx != target_postfx
            if postfx_changed:
                if not self._write_postfx_to_ovstage(prev_postfx, target_postfx):
                    return False
                self._last_postfx_cfg = target_postfx

            # Apply Atmospheric Fog delta if needed (lives on /Render/RenderProduct_Viewport*)
            target_fog_cfg = fog.atmosphere(graph)
            target_up_axis = str(request.get("upAxis", "Y")).upper()
            target_has_fog_vols = any(
                p.HasAttribute("sublayer:fog:sourceVolume") or p.HasAttribute("sublayer:fog:proceduralVolume")
                for p in next_stage.GetPseudoRoot().GetChildren()
            )
            target_fog_state = (target_fog_cfg, target_up_axis, target_has_fog_vols)
            prev_fog_state = getattr(self, "_last_fog_state", None)
            fog_changed = prev_fog_state != target_fog_state
            if fog_changed:
                if not self._write_fog_atmosphere_to_ovstage(prev_fog_state, target_fog_state):
                    self._last_sync_fallback_reason = "fog volume/atmosphere state change"
                    return False
                self._last_fog_state = target_fog_state

            if diff.xform_changed:
                xform_map = {p: (mat, resets) for p, mat, resets in diff.xform_changed}
                self._write_ovstage_xforms(xform_map)
                self._live_ovstage_xforms.update(xform_map)

            point_paths = set(diff.points_changed)
            if replay_delta:
                # Reopening replays the old snapshot and can replace points
                # uploaded directly to RTX, even if their USD values match.
                point_paths.update(skinned_full)
                point_paths.update(
                    str(prim.GetPath()) for prim in next_stage.Traverse()
                    if prim.IsA(UsdGeom.BasisCurves) and prim.HasRelationship("sublayer:surfaceBinding:mesh")
                )
            if point_paths:
                tc = Usd.TimeCode(sample)
                mesh_updates = []
                curve_updates = []
                for p_str in sorted(point_paths):
                    if p_str in skinned_full:
                        pts_vt, nrm_vt = skinned_full[p_str]
                        mesh_updates.append((p_str, pts_vt, nrm_vt))
                    else:
                        prim = next_stage.GetPrimAtPath(p_str)
                        if prim and prim.IsValid() and prim.IsA(UsdGeom.PointBased):
                            pa = UsdGeom.PointBased(prim).GetPointsAttr()
                            pts_val = pa.Get(tc) if pa else None
                            if pts_val is not None and len(pts_val) > 0:
                                curve_updates.append((p_str, np.ascontiguousarray(pts_val, dtype=np.float32)))
                if mesh_updates:
                    self._write_mesh_points_and_normals_to_ovstage(mesh_updates)
                if curve_updates:
                    self._write_hair_points_to_ovstage(curve_updates)

            # Apply scalar light changes directly in-memory
            if diff.light_scalar_changed:
                self._write_light_scalars_to_ovstage(diff.light_scalar_changed)

            self.current_usd_stage = next_stage
            self._ovrtx_skel_bindings = next_bindings
            self.mx_rule_selections = compiled_mx_selections
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_suffix = scene_suffix
            self.last_graph = graph
            self._frame_anim_inventory = None
            sync_eng.commit_diff(diff)
            if not diff.is_noop:
                self._invalidate_stage_pool_entries()
            self.last_update_kind = (
                "stage-diff-noop"
                if (diff.is_noop and not postfx_changed and not fog_changed and not light_structural_paths and not point_instancer_paths and not default_lights_changed)
                else "stage-diff-sync"
            )
            return True
        except Exception as err:
            sys.stderr.write(f"OvstageSyncEngine incremental sync failed; falling back: {err}\n")
            return False

    def _can_reuse_procedural_frame(self, raw_graph, graph, scene_suffix):
        """Cross-frame value deltas are safe only when the scene has no other time samples."""
        if (not raw_graph or not self.last_graph or self.current_usd_stage is None
                or not self.last_suffix or self.last_suffix == scene_suffix
                or self.last_suffix.partition(":materials:")[2] != scene_suffix.partition(":materials:")[2]
                or self.last_graph.get("dependencies") != graph.get("dependencies")):
            return False
        pg = raw_graph.get("proceduralGraph") or {}
        if not any(node.get("data", {}).get("kind") == "frame_input" for node in pg.get("nodes", [])):
            return False
        static_operations = {
            "source", "transform", "group", "output", "camera", "light", "hdri", "postfx",
            "materialx", "material_bind", "assetOverride", "delete", "scatter", "instancer",
        }
        if any(node.get("operation") not in static_operations or "sourceFrame" in node
               for spec in (self.last_graph, graph) for node in spec.get("nodes", [])):
            return False
        return not any(layer.ListAllTimeSamples() for layer in self.current_usd_stage.GetUsedLayers())

    def _try_fast_transform_overlay(self, previous, graph, frame):
        live = self.live_transforms
        changed = usd_graph.transform_only_node(previous, graph, live)
        if changed is None or not live.get(changed["id"]) or self.current_usd_stage is None or self.stage is None:
            return False
        tid = changed["id"]
        live_attrs = [a for a in live[tid] if a and a.IsValid()]
        if not live_attrs:
            return False
        composed_targets = []
        for attr in live_attrs:
            prim = attr.GetPrim()
            if not prim or not prim.IsValid():
                return False
            for cpath in usd_graph.composed_transform_prim_paths(graph, tid, str(prim.GetPath())):
                cprim = self.current_usd_stage.GetPrimAtPath(cpath)
                if not cprim or not cprim.IsValid() or cprim.IsInstanceProxy() or not UsdGeom.Xformable(cprim):
                    return False
                if cpath not in composed_targets:
                    composed_targets.append(cpath)
        if not composed_targets:
            return False
        usd_graph.apply_live_transform_node(changed, live_attrs)
        tc = Usd.TimeCode(float(frame))
        updates = {}
        for cpath in composed_targets:
            cprim = self.current_usd_stage.GetPrimAtPath(cpath)
            xf = UsdGeom.Xformable(cprim)
            local_mat = xf.GetLocalTransformation(tc)
            resets = bool(xf.GetResetXformStack())
            updates[cpath] = (Gf.Matrix4d(local_mat), resets)
        if not hasattr(self, "_live_ovstage_xforms") or self._live_ovstage_xforms is None:
            self._live_ovstage_xforms = {}
        self._live_ovstage_xforms.update(updates)
        self._write_ovstage_xforms(updates)
        self._flush_stage_pool()
        self._pt_spp_at_one = True
        self._pt_max_bounces = 8
        self._pt_stall_count = 0
        return True

    def _try_fast_pose_delta(self, prev_graph, new_graph, sample_frame):
        """Ultra-fast in-place joint slider update when an already-live Pose node changes joints."""
        try:
            live_poses = getattr(self, "live_poses", None)
            if not live_poses or self.current_usd_stage is None or self.stage is None:
                return False
            changed = usd_graph.pose_only_node(prev_graph, new_graph, live_poses)
            if changed is None:
                return False
            import pose_node
            targets = live_poses.get(changed["id"]) or []
            with Usd.EditContext(self.current_usd_stage, self.current_usd_stage.GetRootLayer()):
                if not pose_node.update_live_pose(changed, targets):
                    return False
                attachments = usd_graph.update_rigid_character_attachments(self.current_usd_stage)
            skel_paths = [t_skel_path for _r, _e, t_skel_path, _out in targets]
            self._apply_live_pose_to_ovstage(skel_paths, sample_frame)
            xforms = UsdGeom.XformCache(Usd.TimeCode(float(sample_frame)))
            xform_map = {
                str(prim.GetPath()): xforms.GetLocalTransformation(prim) for prim in attachments
            }
            if xform_map:
                self._write_ovstage_xforms(xform_map)
                self._live_ovstage_xforms.update(xform_map)
                sync_eng = getattr(self, "_sync_engine", None)
                if sync_eng is not None:
                    from dataclasses import replace
                    from ovstage_sync import _xform_tuple
                    for cpath, (local_mat, resets) in xform_map.items():
                        if cpath in sync_eng.live_prims:
                            sync_eng.live_prims[cpath] = replace(
                                sync_eng.live_prims[cpath],
                                xform_sig=_xform_tuple(local_mat, resets),
                            )
            self._invalidate_stage_pool_entries()
            return True
        except Exception as error:
            sys.stderr.write(f"Ovrtx incremental pose update failed; rebuilding scene: {error}\n")
            return False

    def _write_postfx_to_ovstage(self, old_cfg, new_cfg):
        """Write changed PostFX attributes directly to /Render/RenderProduct_Viewport without recompiling the scene.
        Scalar/bool/color changes use direct ovstage.write_attribute; token changes use a 1-prim overlay delta.
        """
        if self.stage is None:
            return False
        old_specs = {name: (kind, val) for name, kind, val in build_postfx_attr_specs(old_cfg)}
        new_specs = build_postfx_attr_specs(new_cfg)
        changed_specs = []
        has_token_change = False
        for name, kind, val in new_specs:
            if old_specs.get(name) != (kind, val):
                if kind == "token":
                    has_token_change = True
                changed_specs.append((name, kind, val))
        if not changed_specs:
            return True
        if has_token_change:
            try:
                overlay = Sdf.Layer.CreateAnonymous("postfx_token_delta.usda")
                if self.overlay_path and os.path.isfile(self.overlay_path):
                    prev_overlay = Sdf.Layer.FindOrOpen(self.overlay_path)
                    if prev_overlay is not None:
                        overlay.TransferContent(prev_overlay)
                tmp_stage = Usd.Stage.Open(overlay)
                for prod_path in _VIEWPORT_PRODUCTS:
                    prod = UsdRender.Product.Define(tmp_stage, prod_path)
                    apply_postfx_to_render_product(prod.GetPrim(), new_cfg if new_cfg is not None else {})
                self._apply_material_delta(overlay)
                return True
            except Exception as err:
                sys.stderr.write(f"Ovrtx PostFX overlay update failed; rebuilding scene: {err}\n")
                return False
        try:
            self.ordinal += 1
            with ovstage.PathDictionary(self.stage) as paths:
                for prod_path in _VIEWPORT_PRODUCTS:
                    prod_plist = paths.create_path_list_from_strings([prod_path])
                    try:
                        prod_query = self.stage.query_from_path_list(prod_plist)
                        for name, kind, val in changed_specs:
                            if kind == "bool":
                                arr = np.asarray([bool(val)], dtype=np.bool_)
                                sem = 0
                            elif kind == "int":
                                arr = np.asarray([int(val)], dtype=np.int32)
                                sem = 0
                            elif kind == "float":
                                arr = np.asarray([float(val)], dtype=np.float32)
                                sem = 0
                            elif kind == "float3":
                                arr = np.asarray([[val[0], val[1], val[2]]], dtype=np.float32)
                                sem = 0
                            elif kind == "color3f":
                                arr = np.asarray([[val[0], val[1], val[2]]], dtype=np.float32)
                                sem = ovstage.AttributeSemantic.COLOR
                            else:
                                return False
                            self.stage.write_attribute(prod_query, name, self.ordinal, arr, is_array=False, semantic=sem).wait()
                    finally:
                        paths.destroy_path_list(prod_plist)
            self.stage.advance_write_floor(self.ordinal).wait()
            return True
        except Exception as err:
            sys.stderr.write(f"Ovrtx fast PostFX update failed; rebuilding scene: {err}\n")
            return False

    def _write_fog_atmosphere_to_ovstage(self, old_state, new_state):
        """Write changed Atmospheric Fog attributes directly to /Render/RenderProduct_Viewport*."""
        if self.stage is None:
            return False
        new_cfg, new_up, new_vols = new_state
        old_cfg, old_up, old_vols = old_state if old_state is not None else (None, None, None)
        # Enabling VDB path-traced volumes for the first time requires a stage rebuild so RTX enables ptvol.
        if new_vols and not old_vols:
            return False

        def _fog_specs(cfg, up_axis, vols_enabled):
            c = fog.settings(cfg)
            vol_on = cfg is not None and c["enabled"] and c["volumetricEnabled"] and not fog.localized_smoke(c)
            dens = max(0.0, float(c["volumetricDensity"]))
            tmd = min(1.0e6, 500.0 / max(dens, 1.0e-4)) if dens > 0.0 else 1.0e6
            atmo_h = 15.0 if c["volumetricAutoBounds"] else max(1.0, float(c["volumetricSize"][1]))
            max_d = 300.0 if c["volumetricAutoBounds"] else max(20.0, float(max(c["volumetricSize"])) * 15.0)
            use_noise = c["volumetricMode"] != "uniform"
            noise_scale = 0.02 / max(float(c["volumetricNoiseScale"]), 0.01)
            noise_min = max(0.0, min(1.0, 1.0 - float(c["volumetricNoiseContrast"])))
            specs = [
                ("omni:rtx:fog:enabled", "bool", cfg is not None and c["enabled"] and c["atmosphereEnabled"]),
                ("omni:rtx:fog:color", "color3f", tuple(float(v) for v in c["color"])),
                ("omni:rtx:fog:colorIntensity", "float", float(c["intensity"])),
                ("omni:rtx:fog:distanceDensity", "float", float(c["distanceDensity"])),
                ("omni:rtx:fog:start:distance", "float", float(c["startDistance"])),
                ("omni:rtx:fog:endDist", "float", float(c["endDistance"])),
                ("omni:rtx:fog:start:height", "float", float(c["height"])),
                ("omni:rtx:fog:height:density", "float", float(c["heightDensity"])),
                ("omni:rtx:fog:height:falloff", "float", float(c["heightFalloff"])),
                ("omni:rtx:fog:zUp:enabled", "bool", str(up_axis or "Y").upper() == "Z"),
                ("omni:rtx:rt:globalVolumetricEffects:enabled", "bool", vol_on),
                ("omni:rtx:pt:ptvol:enabled", "bool", bool(vol_on or vols_enabled)),
                ("omni:rtx:pt:ptfog:ZUp", "bool", str(up_axis or "Y").upper() == "Z"),
            ]
            if vol_on:
                specs.extend([
                    ("omni:rtx:pt:ptvol:fogHeightFallOff", "float", 10.0),
                    ("omni:rtx:rt:inscattering:anisotropyFactor", "float", float(c["volumetricAnisotropy"])),
                    ("omni:rtx:rt:inscattering:densityMult", "float", 1.0 if dens > 0.0 else 0.0),
                    ("omni:rtx:rt:inscattering:atmosphereHeight", "float", atmo_h),
                    ("omni:rtx:rt:inscattering:singleScatteringAlbedo", "color3f", tuple(float(v) for v in c["volumetricColor"])),
                    ("omni:rtx:rt:inscattering:transmittanceColor", "color3f", (0.5, 0.5, 0.5)),
                    ("omni:rtx:rt:inscattering:transmittanceMeasurementDistance", "float", tmd),
                    ("omni:rtx:rt:inscattering:maxDistance", "float", max_d),
                    ("omni:rtx:rt:inscattering:useDetailNoise", "bool", use_noise),
                    ("omni:rtx:rt:inscattering:detailNoiseScale", "float", noise_scale),
                    ("omni:rtx:rt:inscattering:noiseNumOctaves", "uint", int(c["volumetricNoiseOctaves"])),
                    ("omni:rtx:rt:inscattering:noiseScaleRangeMin", "float", noise_min),
                    ("omni:rtx:rt:inscattering:noiseScaleRangeMax", "float", 1.0),
                ])
            return specs

        old_map = {n: (k, v) for n, k, v in _fog_specs(old_cfg, old_up, old_vols)} if old_state is not None else {}
        changed = [
            (n, k, v)
            for n, k, v in _fog_specs(new_cfg, new_up, new_vols)
            if old_map.get(n) != (k, v)
        ]
        if not changed:
            return True
        try:
            self.ordinal += 1
            with ovstage.PathDictionary(self.stage) as paths:
                for prod_path in _VIEWPORT_PRODUCTS:
                    prod_plist = paths.create_path_list_from_strings([prod_path])
                    try:
                        prod_query = self.stage.query_from_path_list(prod_plist)
                        for name, kind, val in changed:
                            if kind == "bool":
                                arr = np.asarray([bool(val)], dtype=np.bool_)
                                sem = 0
                            elif kind == "uint":
                                arr = np.asarray([int(val)], dtype=np.uint32)
                                sem = 0
                            elif kind == "float":
                                arr = np.asarray([float(val)], dtype=np.float32)
                                sem = 0
                            elif kind == "color3f":
                                arr = np.asarray([[val[0], val[1], val[2]]], dtype=np.float32)
                                sem = ovstage.AttributeSemantic.COLOR
                            else:
                                return False
                            self.stage.write_attribute(prod_query, name, self.ordinal, arr, is_array=False, semantic=sem).wait()
                    finally:
                        paths.destroy_path_list(prod_plist)
            self.stage.advance_write_floor(self.ordinal).wait()
            return True
        except Exception as err:
            sys.stderr.write(f"Ovrtx fast Fog atmosphere update failed; rebuilding scene: {err}\n")
            return False

    def _try_fast_groom_delta(self, prev_graph, new_graph, sample_frame):
        """Apply joint attachment transform-only updates directly to ovstage in memory."""
        try:
            if not prev_graph or not new_graph or self.stage is None or self.current_usd_stage is None:
                return False
            live_grooms = getattr(self, "live_grooms", None)
            if not live_grooms:
                return False
            changed = usd_graph.groom_xform_only_changes(prev_graph, new_graph, live_grooms)
            if not changed:
                return False
            with Usd.EditContext(self.current_usd_stage, self.current_usd_stage.GetRootLayer()):
                prim_updates = usd_graph.apply_live_groom_xforms(changed, live_grooms)
            tc = Usd.TimeCode(float(sample_frame))
            xform_map = {}
            sync_eng = getattr(self, "_sync_engine", None)
            from dataclasses import replace
            from ovstage_sync import _xform_tuple
            for prim_path, _ in prim_updates:
                prim = self.current_usd_stage.GetPrimAtPath(prim_path)
                if not prim or not prim.IsValid():
                    continue
                xf = UsdGeom.Xformable(prim)
                local_mat = xf.GetLocalTransformation(tc)
                resets = bool(xf.GetResetXformStack())
                xform_map[prim_path] = (local_mat, resets)
                if sync_eng is not None and prim_path in sync_eng.live_prims:
                    sync_eng.live_prims[prim_path] = replace(
                        sync_eng.live_prims[prim_path],
                        xform_sig=_xform_tuple(local_mat, resets),
                    )
            if xform_map:
                self._write_ovstage_xforms(xform_map)
                self._live_ovstage_xforms.update(xform_map)
            self._invalidate_stage_pool_entries()
            return True
        except Exception as err:
            sys.stderr.write(f"Ovrtx fast groom delta failed; rebuilding scene: {err}\n")
            return False

    def _try_fast_postfx_delta(self, prev_graph, new_graph):
        """Write PostFX-only scalar/bool/color updates directly to /Render/RenderProduct_Viewport in ovstage."""
        if not prev_graph or not new_graph or self.stage is None:
            return False
        if (
            prev_graph.get("targetNodeId") != new_graph.get("targetNodeId")
            or prev_graph.get("edges") != new_graph.get("edges")
            or prev_graph.get("dependencies") != new_graph.get("dependencies")
            or prev_graph.get("proceduralGraph") != new_graph.get("proceduralGraph")
        ):
            return False
        prev_nodes = prev_graph.get("nodes") or []
        new_nodes = new_graph.get("nodes") or []
        if len(prev_nodes) != len(new_nodes):
            return False
        changed_postfx = False
        for pn, nn in zip(prev_nodes, new_nodes):
            if pn.get("id") != nn.get("id") or pn.get("operation") != nn.get("operation"):
                return False
            if pn.get("operation") != "postfx":
                if pn != nn:
                    return False
                continue
            if pn != nn:
                p_clean = {k: v for k, v in pn.items() if k != "postFx"}
                n_clean = {k: v for k, v in nn.items() if k != "postFx"}
                if p_clean != n_clean:
                    return False
                changed_postfx = True
        if not changed_postfx:
            return False
        old_cfg = resolve_graph_postfx(prev_graph)
        new_cfg = resolve_graph_postfx(new_graph)
        if self._write_postfx_to_ovstage(old_cfg, new_cfg):
            self._last_postfx_cfg = new_cfg
            return True
        return False

    def _try_fast_light_delta(self, prev_graph, new_graph, up_axis="Y"):
        """Author Light/HDRI parameter-only edits directly into a sparse delta layer.

        Skips compile_graph (including hair/cloth/skeleton evaluation), shader asset checks,
        and stage.Flatten() whenever only existing light/HDRI attributes or transforms changed.
        Returns None to fall back to the full path if lights were added, removed, renamed, or retyped.
        """
        if not prev_graph or not new_graph or self.base_layer is None:
            return None
        if (
            prev_graph.get("targetNodeId") != new_graph.get("targetNodeId")
            or prev_graph.get("edges") != new_graph.get("edges")
            or prev_graph.get("dependencies") != new_graph.get("dependencies")
            or prev_graph.get("proceduralGraph") != new_graph.get("proceduralGraph")
        ):
            return None
        prev_nodes = prev_graph.get("nodes") or []
        new_nodes = new_graph.get("nodes") or []
        if len(prev_nodes) != len(new_nodes):
            return None

        def _light_structure(node):
            return [
                (
                    str(o.get("lightPath", "")).strip(),
                    o.get("lightType"),
                    o.get("mode"),
                )
                for o in (node.get("lightOverrides") or [])
                if isinstance(o, dict)
            ]

        def _scales_inherited_light_values(node):
            # The flattened preview and the previous delta already include
            # these multipliers. Applying a relative edit there compounds it.
            for override in node.get("lightOverrides") or []:
                if not isinstance(override, dict):
                    continue
                if node.get("lightIntensityScale", 1.0) != 1.0 and override.get("intensity") is None:
                    return True
                if node.get("scale", 1.0) != 1.0 and all(
                    override.get(key) is None for key in ("translate", "rotate", "scale")
                ):
                    return True
            return False

        def _hdri_structure(node):
            cfg = node.get("hdri") if isinstance(node.get("hdri"), dict) else {}
            domes = cfg.get("domes") or []
            return (
                bool(cfg.get("enabled", True)),
                [
                    (
                        str(d.get("primPath", "")).strip(),
                        str(d.get("mode") or "override"),
                        bool(d.get("enabled", True)),
                    )
                    for d in domes
                    if isinstance(d, dict)
                ],
            )

        changed_lighting = False
        light_nodes = []
        hdri_nodes = []
        for pn, nn in zip(prev_nodes, new_nodes):
            if pn.get("id") != nn.get("id") or pn.get("operation") != nn.get("operation"):
                return None
            op = pn.get("operation")
            if op not in ("light", "hdri"):
                if pn != nn:
                    return None
                continue
            if op == "light":
                light_nodes.append(nn)
                if pn != nn:
                    if _light_structure(pn) != _light_structure(nn):
                        return None
                    p_clean = {k: v for k, v in pn.items() if k not in ("lightOverrides", "scale", "lightIntensityScale")}
                    n_clean = {k: v for k, v in nn.items() if k not in ("lightOverrides", "scale", "lightIntensityScale")}
                    if p_clean != n_clean:
                        return None
                    changed_lighting = True
            else:
                hdri_nodes.append(nn)
                if pn != nn:
                    if _hdri_structure(pn) != _hdri_structure(nn):
                        return None
                    p_clean = {k: v for k, v in pn.items() if k != "hdri"}
                    n_clean = {k: v for k, v in nn.items() if k != "hdri"}
                    if p_clean != n_clean:
                        return None
                    changed_lighting = True

        if not changed_lighting:
            return None
        if any(
            _scales_inherited_light_values(node)
            for node in (*prev_nodes, *light_nodes)
            if node.get("operation") == "light"
        ):
            return None

        try:
            overlay = Sdf.Layer.CreateAnonymous("light_fast_delta.usda")
            if self.overlay_path and os.path.isfile(self.overlay_path):
                prev_overlay = Sdf.Layer.FindOrOpen(self.overlay_path)
                if prev_overlay is not None:
                    overlay.TransferContent(prev_overlay)
            overlay.subLayerPaths = [self.base_layer.identifier]
            tmp_stage = Usd.Stage.Open(overlay)
            default_prim = tmp_stage.GetPrimAtPath("/Scene")
            if default_prim and default_prim.IsValid():
                tmp_stage.SetDefaultPrim(default_prim)
            files = {
                d["id"]: d["path"]
                for d in (new_graph.get("dependencies") or [])
                if d.get("id") and d.get("path")
            }
            for ln in light_nodes:
                usd_graph.apply_light_overrides(
                    tmp_stage,
                    ln.get("lightOverrides", []),
                    spatial_scale=ln.get("scale", 1.0),
                    intensity_scale=ln.get("lightIntensityScale", 1.0),
                )
            for hn in hdri_nodes:
                touched_domes = usd_graph.apply_hdri(tmp_stage, hn.get("hdri"), files) or []
                for dome_path in touched_domes:
                    hdri_prim = tmp_stage.GetPrimAtPath(dome_path)
                    if hdri_prim:
                        _orient_rtx_dome(hdri_prim, str(up_axis).upper())
            overlay.subLayerPaths.clear()
            overlay.ClearDefaultPrim()
            return overlay
        except Exception as err:
            sys.stderr.write(f"Fast Light delta fallback to full compile: {err}\n")
            return None

    def _try_fast_globalskin_makeup(self, previous, graph, sample):
        """Update makeup values on a retained GlobalSkin preview without running its upstream graph."""
        from dataclasses import replace
        from globalskin_node import makeup_value_updates
        from ovstage_sync import shader_signature

        if not previous or not graph or self.current_usd_stage is None:
            return False
        if {k: v for k, v in previous.items() if k != 'nodes'} != {k: v for k, v in graph.items() if k != 'nodes'}:
            return False
        old_nodes = {n['id']: n for n in previous['nodes']}
        new_nodes = {n['id']: n for n in graph['nodes']}
        if old_nodes.keys() != new_nodes.keys():
            return False
        changed = [nid for nid in new_nodes if old_nodes[nid] != new_nodes[nid]]
        if len(changed) != 1:
            return False
        skin_id = changed[0]
        # Downstream nodes must preserve the GlobalSkin material namespace and bindings.
        cursor = graph['targetNodeId']
        passthrough = {'output', 'camera', 'postfx', 'light', 'hdri'}
        while cursor != skin_id:
            inputs = [edge['source'] for edge in graph.get('edges', ()) if edge['target'] == cursor]
            if new_nodes[cursor].get('operation') not in passthrough or len(inputs) != 1:
                return False
            cursor = inputs[0]
        before, after = old_nodes[skin_id], new_nodes[skin_id]
        if after.get('operation') != 'globalskin' or {k: v for k, v in before.items() if k != 'globalSkin'} != {k: v for k, v in after.items() if k != 'globalSkin'}:
            return False
        if not isinstance(before.get('globalSkin'), dict) or not isinstance(after.get('globalSkin'), dict):
            return False
        source = self.current_usd_stage
        updates = makeup_value_updates(source, skin_id, before['globalSkin'], after['globalSkin'])
        if not updates:
            return False
        sync = self._sync_engine
        prim_paths = {str(path.GetPrimPath()) for path in updates}
        if not sync.has_baseline() or not prim_paths <= sync.live_prims.keys():
            return False
        try:
            # Keep the original graph stage immutable and retain all previous preview opinions.
            session = Sdf.Layer.CreateAnonymous('globalskin_makeup_session.usda')
            session.TransferContent(source.GetSessionLayer())
            composed = Usd.Stage.Open(source.GetRootLayer(), session, source.GetPathResolverContext())
            composed.SetEditTarget(session)
            delta = Sdf.Layer.CreateAnonymous('globalskin_makeup_delta.usda')
            old_overlay = self.overlay_path
            if old_overlay:
                previous_delta = Sdf.Layer.FindOrOpen(old_overlay)
                if not previous_delta:
                    return False
                delta.TransferContent(previous_delta)
            delta_stage = Usd.Stage.Open(delta)
            for path, (type_name, value) in updates.items():
                composed.GetAttributeAtPath(path).Set(value)
                shader = delta_stage.DefinePrim(path.GetPrimPath(), 'Shader')
                shader.CreateAttribute(path.name, type_name, custom=False).Set(value)

            phase('updating GlobalSkin makeup values')
            self._apply_material_delta(delta)
            self.current_usd_stage = composed
            tc = Usd.TimeCode(sample)
            for path in prim_paths:
                sync.live_prims[path] = replace(sync.live_prims[path], shader_sig=shader_signature(composed.GetPrimAtPath(path), tc))
            self._invalidate_stage_pool_entries()
            if old_overlay and old_overlay != self.overlay_path:
                self._delete_snapshot(old_overlay)
            return True
        except Exception as error:
            sys.stderr.write(f'Fast GlobalSkin makeup update failed; evaluating graph: {error}\n')
            return False

    def _try_apply_fast_materialx_delta(self, prev_graph, new_graph):
        """Apply MaterialX value updates directly through a sparse delta layer.

        Reuses the loaded geometry when MaterialX rules and binding targets are
        stable. Texture edits can author a replacement shader network at a new
        path, so clearing a slot doesn't inherit the previous shader connections.
        """
        if not prev_graph or not new_graph or self.base_layer is None:
            return None
        # Instancer prototypes reference private upstream material snapshots. Recompile
        # them before planning the ordinary full-stage material delta.
        if any(n.get("operation") == "instancer" for n in new_graph.get("nodes", [])):
            return None
        if any(prev_graph.get(k) != new_graph.get(k) for k in ("edges", "targetNodeId", "namespaceVersion")):
            return None
        prev_pg = prev_graph.get("proceduralGraph")
        new_pg = new_graph.get("proceduralGraph")
        changed_pg = False
        if prev_pg != new_pg:
            import procedural_mtlx
            if procedural_mtlx.graph_topology_signature(prev_pg) != procedural_mtlx.graph_topology_signature(new_pg):
                return None
            changed_pg = True
        prev_nodes = prev_graph.get("nodes") or []
        new_nodes = new_graph.get("nodes") or []
        if len(prev_nodes) != len(new_nodes):
            return None

        texture_keys = (
            "baseColorTextureDependencyId", "roughnessTextureDependencyId",
            "metallicTextureDependencyId", "normalTextureDependencyId",
            "bumpTextureDependencyId", "opacityTextureDependencyId",
            "emissionTextureDependencyId", "transmissionTextureDependencyId",
        )
        old_files, files = [
            {d["id"]: d["path"] for d in (g.get("dependencies") or [])}
            for g in (prev_graph, new_graph)
        ]
        removed_textures, added_textures = set(), set()
        other_material_change = changed_pg

        def _strip_mx_params(mat):
            if not isinstance(mat, dict):
                return mat
            keep_keys = (
                "name",
                "bindingTargets",
                "baseColorTexture",
                "roughnessTexture",
                "metallicTexture",
                "normalTexture",
                "bumpTexture",
                "opacityTexture",
                "emissionTexture",
                "subsurfaceColorTexture",
                "subsurfaceColorTextureDependencyId",
                "noise",
                "uvMode",
            )
            return {k: mat.get(k) for k in keep_keys if k in mat}

        def _mx_structure(node):
            rules = node.get("materialXRules")
            if rules is not None:
                return [
                    {
                        "id": r.get("id"),
                        "enabled": r.get("enabled"),
                        "mode": r.get("mode"),
                        "overrideParams": sorted(r.get("overrideParams") or []),
                        "searchType": r.get("searchType"),
                        "query": r.get("query"),
                        "material": _strip_mx_params(r.get("material")),
                    }
                    for r in rules
                ]
            return _strip_mx_params(node.get("materialX"))

        changed_mx = changed_pg
        mx_nodes = []
        for pn, nn in zip(prev_nodes, new_nodes):
            p_op = pn.get("operation") or (pn.get("data") or {}).get("operation")
            n_op = nn.get("operation") or (nn.get("data") or {}).get("operation")
            if pn.get("id") != nn.get("id") or p_op != n_op:
                return None
            if n_op != "materialx":
                if pn != nn:
                    return None
                continue
            # Override rules compose target-local material references and bindings.
            # Rebuild from the graph so the renderer sees those arcs resolved against
            # the upstream materials, before any selective preview fallback.
            if any(rule.get("mode") == "override" and rule.get("enabled", True)
                   and rule.get("query") and (rule.get("overrideParams") or rule.get("baseColorCorrection"))
                   for node in (pn, nn) for rule in node.get("materialXRules") or []):
                return None
            mx_nodes.append(nn)
            if pn != nn:
                if _mx_structure(pn) != _mx_structure(nn):
                    return None
                p_clean = {k: v for k, v in pn.items() if k not in ("materialX", "materialXRules")}
                n_clean = {k: v for k, v in nn.items() if k not in ("materialX", "materialXRules")}
                if p_clean != n_clean:
                    return None
                old_materials, new_materials = [
                    [r.get("material") or {} for r in n["materialXRules"]]
                    if n.get("materialXRules") is not None else [n.get("materialX") or {}]
                    for n in (pn, nn)
                ]
                for old_mat, new_mat in zip(old_materials, new_materials):
                    other_material_change |= (
                        {k: v for k, v in old_mat.items() if k not in texture_keys}
                        != {k: v for k, v in new_mat.items() if k not in texture_keys}
                    )
                    for key in texture_keys:
                        old_id, new_id = old_mat.get(key), new_mat.get(key)
                        if (old_id or None) == (new_id or None):
                            continue
                        for dep_id, paths, changed_ids in (
                            (old_id, old_files, removed_textures),
                            (new_id, files, added_textures),
                        ):
                            if dep_id:
                                path = paths.get(dep_id)
                                if not path or not os.path.isabs(path) or not os.path.isfile(path):
                                    return None
                                changed_ids.add(dep_id)
                changed_mx = True

        if not changed_mx or not mx_nodes:
            return None
        if (old_files.keys() - files.keys()) - removed_textures or (files.keys() - old_files.keys()) - added_textures:
            return None
        if any(old_files[k] != files[k] for k in old_files.keys() & files.keys()):
            return None
        texture_changed = bool(added_textures or removed_textures)
        if texture_changed:
            # Stored selectors refer to the MaterialX node's own USD namespace. Reuse
            # them only when downstream nodes pass those paths through without merging
            # branches, reassigning shader inputs or generating geometry from materials.
            if (other_material_change or len(mx_nodes) != 1
                    or self.material_diagnostics or self.material_fallbacks):
                return None
            material_node = mx_nodes[0]
            if material_node.get("materialXRules") is not None and material_node["id"] not in self.mx_rule_selections:
                return None
            passthrough = {"output", "camera", "postfx", "light", "hdri"}
            nodes_by_id = {n["id"]: n for n in new_nodes}
            edges = new_graph.get("edges") or []
            cursor = new_graph["targetNodeId"]
            while cursor != material_node["id"]:
                inputs = [e["source"] for e in edges if e["target"] == cursor]
                if nodes_by_id[cursor].get("operation") not in passthrough or len(inputs) != 1:
                    return None
                cursor = inputs[0]

        try:
            overlay = Sdf.Layer.CreateAnonymous("mx_fast_delta.usda")
            # Preserve any active non-MaterialX delta opinions (e.g. Light, HDRI, Transform)
            # currently applied on top of self.base_layer so fast MaterialX edits never reset them.
            if self.overlay_path and os.path.isfile(self.overlay_path):
                prev_overlay = Sdf.Layer.FindOrOpen(self.overlay_path)
                if prev_overlay is not None:
                    overlay.TransferContent(prev_overlay)
            overlay.subLayerPaths = [self.base_layer.identifier]
            tmp_stage = Usd.Stage.Open(overlay)
            default_prim = tmp_stage.GetPrimAtPath("/Scene")
            if default_prim and default_prim.IsValid():
                tmp_stage.SetDefaultPrim(default_prim)
            for mx_node in mx_nodes:
                node_id = mx_node.get("id")
                selected_override = (
                    self.mx_rule_selections.get(node_id)
                    if mx_node.get("materialXRules") is not None
                    else None
                )
                usd_graph.author_materialx_rules(
                    tmp_stage,
                    mx_node,
                    files,
                    procedural_graph=new_graph.get("proceduralGraph"),
                    selected_override=selected_override,
                )
            overlay.subLayerPaths.clear()
            overlay.ClearDefaultPrim()
            if texture_changed:
                overlay.customLayerData = {**overlay.customLayerData, "orchflowMaterialXPreview": True}
            def _promote_overs(prim_spec):
                if prim_spec.specifier == Sdf.SpecifierOver:
                    prim_spec.specifier = Sdf.SpecifierDef
                for child in prim_spec.nameChildren:
                    _promote_overs(child)
            for root_prim in overlay.rootPrims:
                _promote_overs(root_prim)
            return self._apply_material_delta(overlay), texture_changed
        except Exception as err:
            sys.stderr.write(f"Fast MaterialX delta fallback to full compile: {err}\n")
            return None

    def _apply_material_delta(self, delta):
        new_path = export_preview_snapshot(delta) if len(delta.rootPrims) else None
        try:
            self._apply_material_delta_path(new_path)
        except Exception:
            if new_path and os.path.isfile(new_path):
                try:
                    os.remove(new_path)
                except OSError:
                    pass
            raise
        return new_path

    def _register_render_graph(self, key, graph):
        if len(self.render_graphs) >= 32 and key not in self.render_graphs:
            evicted = next(iter(self.render_graphs))
            self.render_graphs.pop(evicted)
            self.render_graph_hashes.pop(evicted, None)
        self.render_graphs[key] = graph
        self.render_graph_hashes[key] = hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()

    def render_output(self, request):
        import io
        import os
        import tempfile
        from pathlib import Path
        import numpy as np
        from PIL import Image
        from output_writer import compute_sequence_upsert_plan, write_exr

        settings = request.get("outputSettings") or {}
        name = str(settings.get("name") or "render").strip() or "render"
        directory = str(settings.get("directory") or "").strip()
        if not directory:
            raise ValueError("Output directory cannot be empty")
        fmt = str(settings.get("format") or "png").lower()
        if fmt not in ("png", "jpg", "exr"):
            raise ValueError(f"Unsupported output format: {fmt}")
        mode = str(settings.get("mode") or "single").lower()
        if mode not in ("single", "sequence"):
            raise ValueError(f"Unsupported output mode: {mode}")
        width = int(settings.get("width") or request.get("width") or 1920)
        height = int(settings.get("height") or request.get("height") or 1080)
        jpg_quality = max(1, min(100, int(settings.get("jpgQuality") or 92)))
        exr_passes = list(settings.get("exrPasses") or ["color"])
        upsert_sequence = bool(settings.get("upsertSequence", True))

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        if mode == "single":
            fnum = float(request.get("frame", 1.0))
            target_path = str(out_dir / f"{name}.{fmt}")
            is_update = os.path.exists(target_path)
            tasks = [(fnum, target_path, is_update)]
            frames_preserved = []
        else:
            frame_start = int(settings.get("frameStart") if settings.get("frameStart") is not None else 1)
            frame_end = int(settings.get("frameEnd") if settings.get("frameEnd") is not None else 100)
            frame_step = max(1, int(settings.get("frameStep") or 1))
            padding = max(1, min(8, int(settings.get("framePadding") or 4)))
            tasks, frames_preserved = compute_sequence_upsert_plan(
                out_dir, name, fmt, frame_start, frame_end, frame_step, padding, upsert_sequence
            )

        files_written = []
        frames_created = []
        frames_updated = []

        for frame_index, (fnum, target_path, is_update) in enumerate(tasks):
            frame_req = dict(request)
            if isinstance(request.get("camera"), dict):
                for ck, cv in request["camera"].items():
                    if ck not in frame_req:
                        frame_req[ck] = cv
            frame_req["operation"] = "render"
            frame_req["preparedPreview"] = False
            # Check linked files at job start without tearing down a current population.
            frame_req["checkOutputDependencies"] = frame_index == 0
            frame_req["frame"] = float(fnum)
            frame_req["width"] = width
            frame_req["height"] = height
            frame_req["interactive"] = False
            frame_req["pick"] = None
            frame_req["binaryFrame"] = True
            samples = max(1, int(settings.get("samples") or request.get("samples") or 64))
            # Keep iterations small, with the total accumulation budget set
            # independently. The viewport renderer deliberately returns early.
            frame_req["samples"] = 1
            rtx_mode = str(settings.get("rtxMode") or "pathTracing")
            frame_req["ovrtxMode"] = rtx_mode
            frame_req["maxSamples"] = samples
            result = self.render(frame_req)
            target = samples if rtx_mode == "pathTracing" else 16
            best_samples = -1
            stalled = 0
            while True:
                progress = result.get("raySamples", {})
                current = int(progress.get("current", 0))
                if result.get("converged") and current >= target:
                    break
                if current > best_samples:
                    best_samples = current
                    stalled = 0
                else:
                    stalled += 1
                if stalled >= 12:
                    raise RuntimeError(f"RTX output frame {fnum:g} stalled at {current}/{target} samples")
                phase(f"rendering output frame {fnum:g} ({current}/{target} samples)", timeout=180)
                frame_req = {**frame_req, "checkOutputDependencies": False, "reload": False}
                result = self.render(frame_req)
            phase(f"saving output frame {fnum:g}", timeout=180)
            if isinstance(result, dict) and result.get("_binary_bytes"):
                raw = bytes(result["_binary_bytes"])
                if result.get("encoding") == "rgba":
                    w_out = int(result.get("width") or width)
                    h_out = int(result.get("height") or height)
                    img = Image.frombytes("RGBA", (w_out, h_out), raw)
                else:
                    img = Image.open(io.BytesIO(raw))
            elif isinstance(result, dict) and isinstance(result.get("image"), str) and "," in result["image"]:
                import base64
                img = Image.open(io.BytesIO(base64.b64decode(result["image"].split(",", 1)[1])))
            else:
                raise RuntimeError("Omniverse RTX did not return image bytes")
            target = Path(target_path)
            if fmt in ("png", "jpg"):
                fd, tmp_path = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=f".{fmt}", dir=str(target.parent))
                os.close(fd)
                try:
                    if fmt == "jpg":
                        img.convert("RGB").save(tmp_path, format="JPEG", quality=jpg_quality)
                    else:
                        img.save(tmp_path, format="PNG")
                    os.replace(tmp_path, target)
                except Exception:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
            else:
                rgba = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
                channels = {
                    "R": rgba[:, :, 0],
                    "G": rgba[:, :, 1],
                    "B": rgba[:, :, 2],
                    "A": rgba[:, :, 3],
                }
                write_exr(target_path, img.width, img.height, channels)

            files_written.append(target_path)
            if is_update:
                frames_updated.append(fnum)
            else:
                frames_created.append(fnum)

        return {
            "filesWritten": files_written,
            "framesCreated": frames_created,
            "framesUpdated": frames_updated,
            "framesPreserved": frames_preserved,
            "format": fmt,
            "passes": exr_passes if fmt == "exr" else ["color"],
        }

    def _render_dependency_key(self, graph, stage_path, check=False):
        previous = getattr(self, "_render_dependency_state", None)
        if not check and previous is not None and previous[:2] == (graph, stage_path):
            return previous[2]
        revisions = usd_graph.preview_dependency_revisions(
            graph, extra_paths=(stage_path,) if stage_path else (),
        )
        linked = []
        for path, modified, _ in revisions:
            if modified is None or Path(path).suffix.lower() not in (".sublayer", ".orchflow"):
                continue
            try:
                linked.append((path, usd_graph._sublayer_project_stamp(path)))
            except OSError:
                linked.append((path, None))
        key = hashlib.sha256(repr((revisions, linked)).encode("utf-8")).hexdigest()
        self._render_dependency_state = (graph, stage_path, key)
        return key

    @staticmethod
    def _popup_preview_key(request):
        """Identity of the popup background, including the selected anatomy."""
        names = ("graphKey", "path", "frame", "cameraSession", "frameFit", "frameTarget",
                 "yaw", "pitch", "zoom", "panX", "panY", "projection", "fov", "upAxis",
                 "ovrtxMode", "materials", "isolatedPrim", "hiddenPrims", "popupMode",
                 "activeCacheEditNodeId", "activeHairNodeId", "ecorcheVis", "showCacheMask", "anatomyLivePreview")
        return json.dumps([request.get(name) for name in names], sort_keys=True)

    def _can_reblit_cloth_popup(self, request):
        if not request.get("popupHoverOnly") or not request.get("popupSkipImage"):
            return False
        if any(request.get(name) for name in ("graph", "reload", "hairBrush", "cacheBrush",
                "furMaskBrush", "clothSimStep", "pick", "gizmoStroke")):
            return False
        key = request.get("graphKey")
        if key and key not in self.render_graphs:
            return False
        return self._popup_preview_key(request) == getattr(self, "_popup_clean_key", None)

    def render(self, request):
        self._ensure_initialized()
        t_total_start = time.time()
        full_rtx_this_frame = False
        self._last_sync_fallback_reason = None

        width = max(16, int(request.get("width", 800)))
        height = max(16, int(request.get("height", 600)))
        if request.get("nativePopup") and self.native_popup is not None and self.native_popup.is_open():
            cs = getattr(self.native_popup, "_canvas_size", None)
            if isinstance(cs, (tuple, list)) and len(cs) == 2:
                pw, ph = int(cs[0] or 0), int(cs[1] or 0)
                if pw >= 64 and ph >= 64:
                    width, height = pw, ph
        live_anatomy = bool(request.get("anatomyLivePreview"))
        # Keep the existing popup resolution AND render mode during live AnatomyPhys
        # rather than resizing or flipping pathTracing <-> realtime, which previously
        # changed scene_suffix, rebuilt current_usd_stage, orphaned _WHOLE_HUMAN_SESSIONS,
        # and caused a ~30s Z-Anatomy refit that reset Apply All muscle/fat edits!
        interactive = bool(request.get("interactive", False)) or live_anatomy
        render_mode = request.get("ovrtxMode", "realtime")
        if not isinstance(render_mode, str) or render_mode not in _RENDER_MODES:
            raise ValueError("NVIDIA render mode must be Real-Time Path Tracing or Path Tracing")

        # Hair cursor updates use the original native-only presentation path.
        # Only cloth needs to validate the cached anatomy overlay against the graph.
        cloth_popup = request.get("popupMode") == "cloth"
        if (
            request.get("popupHoverOnly")
            and (not cloth_popup or self._can_reblit_cloth_popup(request))
            and request.get("nativePopup")
            and not request.get("hairBrush")
            and not request.get("cacheBrush")
            and self.native_popup is not None
            and self.native_popup.is_open()
            and getattr(self, "_popup_clean_u8", None) is not None
            and getattr(self, "_popup_clean_meta", None) is not None
            and self._popup_clean_meta[1] == width
            and self._popup_clean_meta[0] == height
        ):
            try:
                import warp as wp
                from hair_kernels import draw_brush_circle_cuda, draw_polyline_cuda
                clean_u8 = self._popup_clean_u8
                ah, aw, sp = self._popup_clean_meta
                if getattr(self, "_popup_draw_u8", None) is None or self._popup_draw_u8.shape != clean_u8.shape:
                    self._popup_draw_u8 = wp.clone(clean_u8)
                else:
                    wp.copy(self._popup_draw_u8, clean_u8)
                popup_status = request.get("popupStatus")
                if isinstance(popup_status, str) and popup_status:
                    self.native_popup.set_status(popup_status)
                if "popupHairFx" in request:
                    self.native_popup.set_hair_fx(request["popupHairFx"])
                popup_toggles = request.get("popupToggles")
                if isinstance(popup_toggles, dict):
                    self.native_popup.set_toggles(popup_toggles)
                popup_tool = request.get("popupTool")
                if isinstance(popup_tool, str) and popup_tool:
                    self.native_popup.set_active_tool(popup_tool)
                popup_draw_curve = request.get("popupDrawCurve")
                if isinstance(popup_draw_curve, list) and len(popup_draw_curve) >= 2:
                    draw_polyline_cuda(self._popup_draw_u8, ah, aw, popup_draw_curve)
                r_px = float(request.get("popupBrushRadiusPx", 0.0) or 0.0)
                if r_px > 1.0:
                    hnx, hny = self.native_popup.last_hover_norm()
                    draw_brush_circle_cuda(self._popup_draw_u8, ah, aw, hnx, hny, r_px)
                elif cloth_popup and isinstance(popup_tool, str) and popup_tool in ("muscle", "fat", "bone", "cartilage", "skinStretch"):
                    from hair_kernels import draw_surface_dots_cuda
                    hnx, hny = self.native_popup.last_hover_norm()
                    cached_dots = getattr(self, "_last_surface_dots", None)
                    if cached_dots:
                        draw_surface_dots_cuda(self._popup_draw_u8, ah, aw, cached_dots, hover_nx=hnx, hover_ny=hny)
                presented = self.native_popup.present_cuda(self._popup_draw_u8.ptr, aw, ah, cuda_stream=sp)
                if cloth_popup and not presented:
                    raise RuntimeError("Popup stopped accepting cached frames")
                base_resp = dict(getattr(self, "_last_popup_response", None) or {})
                base_resp.update({
                    "width": aw,
                    "height": ah,
                    "renderer": "OmniverseRTX",
                    "renderMode": render_mode,
                    "samples": 1,
                    "targetSamples": 1,
                    "converged": True,
                    "dataUrl": "",
                    "image": "",
                    **({"encoding": "popup"} if cloth_popup else {}),
                    "surfaceDots": list(getattr(self, "_last_surface_dots", None) or []),
                    "nativePopupOpen": self.native_popup.is_open(),
                    "reused": True,
                    "elapsedMs": round((time.time() - t_total_start) * 1000, 1),
                })
                return base_resp
            except Exception as hover_err:
                sys.stderr.write(f"Native CUDA pop-up hover reblit failed: {hover_err}\n")

        self._population_sample = float(request.get("frame", 0))
        t_scene_start = time.perf_counter()
        # 1. Compile or obtain the USD stage
        graph = request.get("graph")
        stage_path = request.get("path")
        graph_key = request.get("graphKey")
        if isinstance(graph, str):
            graph = json.loads(graph)
        if graph_key:
            if not isinstance(graph_key, str) or len(graph_key) > 100:
                raise ValueError("Invalid render graph handle")
            if graph:
                self._register_render_graph(graph_key, graph)
            else:
                graph = self.render_graphs.get(graph_key)
                if graph is None:
                    raise ValueError("Unknown render graph handle; register graph again")
        raw_graph = graph
        dependency_key = self._render_dependency_key(
            raw_graph, stage_path, bool(request.get("checkOutputDependencies") or request.get("reload")),
        )
        graph = usd_graph.resolve_scene_parameters(raw_graph, self._population_sample)
        if graph_key and graph is raw_graph:
            graph_hash = self.render_graph_hashes[graph_key]
        else:
            graph_json = json.dumps(graph, sort_keys=True) if graph else stage_path or ""
            graph_hash = hashlib.sha256(graph_json.encode("utf-8")).hexdigest()
        graph_hash += usd_graph.animation_environment_revision(graph)
        self._current_render_graph = graph
        outline_key = graph_hash if graph else stage_path

        # Retain the frame in cache keys even when a renderer delta can reuse a population.
        isolated_prim = request.get("isolatedPrim")
        hidden_prims = sorted(set(request.get("hiddenPrims") or []))
        up_axis = str(request.get("upAxis", "Y")).upper()
        req_mat_mode = str(request.get("materials", "auto"))
        base_mat_key = "auto" if req_mat_mode == "solid" else req_mat_mode
        static_scene_key = str(outline_key or "") + ":materials:" + base_mat_key + ":mode:" + render_mode + ":up:" + up_axis
        scene_suffix = ":frame:" + str(request.get("frame", 0)) + ":materials:" + base_mat_key + ":mode:" + render_mode + ":up:" + up_axis
        fog_cfg = fog.atmosphere(graph)
        fog_key = json.dumps([n.get("fog") for n in fog.active_nodes(graph)], sort_keys=True)
        scene_suffix += ":fog:" + fog_key + ":deps:" + dependency_key
        static_scene_key += ":fog:" + fog_key + ":deps:" + dependency_key
        graph_hash += scene_suffix
        target_spp = max(1, int(request.get("maxSamples", 512))) if render_mode == "pathTracing" else 16
        switched_scene = (graph_hash != self.last_graph_hash) or bool(request.get("reload"))
        editable_hair_id = usd_graph.editable_hair_node_id(graph, request.get("activeHairNodeId"))
        if request.get("prepareHairSession") is False and not request.get("hairBrush"):
            editable_hair_id = None
        needs_hair_session = editable_hair_id is not None and editable_hair_id != self.prepared_hair_node_id
        scene_changed = switched_scene or self.temp_usd_path is None or needs_hair_session
        projection = str(request.get("projection") or "perspective")
        if projection not in ("perspective", "orthographic"):
            raise ValueError("Camera projection must be perspective or orthographic")
        is_ortho = projection == "orthographic"
        active_product = "/Render/RenderProduct_ViewportOrtho" if is_ortho else "/Render/RenderProduct_Viewport"
        active_cam_path = "/Render/OrthoCamera" if is_ortho else "/Render/Camera"
        previous_projection = getattr(self, "_last_projection", None)
        projection_changed = previous_projection is not None and projection != previous_projection
        camera_key = tuple(
            tuple(v) if isinstance(v, list) else v
            for v in (
                request.get(key)
                for key in (
                    "yaw", "pitch", "zoom", "panX", "panY", "projection", "fov",
                    "dofEnabled", "focusDistance", "fStop", "anchorCenter", "anchorRadius",
                    "cameraSession", "frameFit", "frame", "frameTarget", "orbitPivotSeq",
                    "upAxis", "transformGizmoNodeId",
                )
            )
        )
        camera_changed = camera_key != self.last_camera_key
        self.last_update_kind = "camera" if camera_changed else "refining"
        fast_texture_update = False
        if camera_changed:
            self._pt_stall_count = 0
        settled_from_interactive = (not interactive) and bool(getattr(self, "_last_interactive", False))
        size_changed = (width != self.last_width) or (height != self.last_height)
        if size_changed:
            self._discard_retained_population()
        prepared_key = self._prepared_preview_key(graph, graph_hash, request, width, height) if scene_changed else None
        rebuild_reason = "rebuild reason unavailable"
        if request.get("reload"):
            rebuild_reason = "preview reload requested"
        elif self.temp_usd_path is None:
            rebuild_reason = "no prepared preview"
        elif needs_hair_session:
            rebuild_reason = "hair editing session requested"
        elif (graph or {}).get("targetNodeId") != (self.last_graph or {}).get("targetNodeId"):
            rebuild_reason = "preview target changed"
        elif scene_suffix != self.last_suffix:
            rebuild_reason = "frame or render settings changed"
        elif graph != self.last_graph:
            rebuild_reason = "scene inputs changed"
        flatten_diagnostics = []
        requires_flatten_approval = (
            request.get("confirmPreviewFlatten") and not request.get("previewFlattenApproved")
        )

        live_hair_preview = bool(graph and any(usd_graph.is_live_hair_node(n) for n in graph.get("nodes", [])))
        groom_committed = (
            scene_changed and self.current_usd_stage is not None and self.temp_usd_path
            and not needs_hair_session and not request.get("reload") and not request.get("clearScene")
            and self.pending_groom_graph == (graph, request.get("cameraSession"), scene_suffix)
        )
        groom_frame = self.pending_groom_frame
        same_sample = self.last_suffix == scene_suffix
        reuse_procedural_frame = (
            scene_changed and not size_changed and not self.live_groom_modified
            and not needs_hair_session and not request.get("reload") and not request.get("clearScene")
            and self._can_reuse_procedural_frame(raw_graph, graph, scene_suffix)
        )
        previous_delta_path = self.overlay_path
        if scene_changed:
            self.pending_groom_graph = None
            self.pending_groom_frame = None
        if request.get("reload") or request.get("clearScene"):
            self.pending_cache_commit = None
            if not requires_flatten_approval:
                self._flush_stage_pool()
            if request.get("reload"):
                usd_graph.clear_graph_caches()
                if getattr(self, "_sync_engine", None) is not None:
                    self._sync_engine.reset()
                if self.renderer is not None:
                    try:
                        self.renderer.detach_ovstage()
                    except Exception:
                        pass
        elif (
            scene_changed
            and self.stage is not None
            and self.current_usd_stage is not None
            and self.last_graph is not None
            and graph is not None
            and self._matches_pending_cache_commit(self.last_graph, graph, scene_suffix)
        ):
            self.pending_cache_commit = None
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_graph = graph
            self.last_update_kind = "cache-commit-fast"
            scene_changed = False
        elif scene_changed and not needs_hair_session and (
            saved := self._lookup_prepared_preview(prepared_key, diagnostics=flatten_diagnostics)
        ) is not None:
            stage_state = saved["state"]
            for field in ("current_usd_stage", "material_diagnostics", "material_fallbacks", "material_keepalive",
                          "graph_stages", "graph_stats", "mx_rule_selections", "live_poses", "live_grooms"):
                setattr(self, field, stage_state[field])
            self._ovrtx_skel_bindings = stage_state["ovrtx_skel_bindings"]
            self._ovrtx_skel_cache = stage_state["ovrtx_skel_cache"]
            self._initial_pose_points = stage_state["initial_pose_points"]
            retained = self._populate_prepared_preview(
                saved["path"], self.current_usd_stage, request, size_changed, retain=True,
                resolution_override=(width, height))
            self.live_transforms = {}
            self._transform_overlay_layer = None
            self._live_ovstage_xforms = {}
            self.prepared_hair_node_id = None
            self.live_groom_modified = False
            self.scene_camera_anchor = saved["anchor"]
            self.base_layer = saved["flat"]
            self.last_base_key = saved["base_key"]
            self._last_postfx_cfg = saved["postfx"]
            self._last_fog_state = saved.get("fog_state")
            self.last_outline_key, self.last_graph_hash = outline_key, graph_hash
            self.last_static_scene_key, self.last_suffix = static_scene_key, scene_suffix
            self.last_graph = graph
            self.stage_pool[graph_hash] = stage_state
            self._pt_spp_at_one = render_mode == "pathTracing" and target_spp > 1
            self._pt_max_bounces = 8
            self._pt_stall_count = 0
            self._last_projection = None
            self.last_width, self.last_height = width, height
            self.last_update_kind = "retained-scene" if retained else "cache-hit"
            self._capture_sync_baseline(float(request.get("frame", 0)))
            scene_changed = size_changed = False
            camera_changed = True
        elif groom_committed:
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_graph = graph
            self.last_update_kind = "groom-commit"
            scene_changed = switched_scene = False
            if (
                groom_frame is not None and groom_frame[0] == usd_graph.groom_frame_view(request)
                and not request.get("pick") and not request.get("hairBrush")
                and not (groom_frame[1].get("encoding") == "popup" and not request.get("popupSkipImage"))
            ):
                self._last_interactive = interactive
                return reuse_presented_image({
                    **groom_frame[1], "updateKind": "groom-commit", "interactive": interactive,
                    "renderMs": 0.0, "captureMs": 0.0, "sceneMs": 0.0, "stepMs": 0.0, "steps": 0,
                }, request)
        elif (
            needs_hair_session and not switched_scene and self.temp_usd_path
            and self.current_usd_stage is not None and not self.live_groom_modified
            and not request.get("reload") and not request.get("clearScene")
        ):
            # An unchanged graph already has the correct rendered geometry.
            # Evaluate its interactive Hair nodes to initialize their Warp
            # sessions without flattening or repopulating the live RTX scene.
            phase("preparing hair editing session", timeout=300)
            usd_graph.compile_graph(graph, frame=float(request.get('frame', 0)), interactive_hair=True)
            self.prepared_hair_node_id = editable_hair_id
            scene_changed = False
        elif (
            scene_changed
            and not request.get("reload")
            and not request.get("clearScene")
            and not needs_hair_session
            and not self.live_groom_modified
            and self._transform_overlay_layer is None
            and self.current_usd_stage is not None
            and self.stage is not None
            and self.temp_usd_path
            and getattr(self, "last_static_scene_key", None) == static_scene_key
        ):
            # Fast frame-only playback / scrubbing / cloth-sim path: same graph & settings, only `frame` changed.
            # Avoids recompiling, flattening, exporting a new .usdc, or tearing down/reloading RTX on every frame.
            from pxr import UsdSkel
            req_frame = float(request.get("frame", 0))
            tc = Usd.TimeCode(req_frame)
            anim_cache_key = (id(self.current_usd_stage), static_scene_key)
            anim_info = getattr(self, "_frame_anim_inventory", None)
            if anim_info is None or anim_info.get("key") != anim_cache_key:
                has_point_instancer_anim = False
                has_skel_anim = False
                anim_xform_paths = []
                anim_point_paths = []
                skel_mesh_paths = set()
                for _sp, (_sq, _smeshes) in (getattr(self, "_ovrtx_skel_bindings", None) or {}).items():
                    for _mpath_str, *_ in _smeshes:
                        skel_mesh_paths.add(_mpath_str)
                for p in self.current_usd_stage.Traverse():
                    if p.IsInstanceProxy():
                        continue
                    if p.IsA(UsdSkel.Animation):
                        anim = UsdSkel.Animation(p)
                        if (
                            (anim.GetTranslationsAttr() and anim.GetTranslationsAttr().GetNumTimeSamples() > 1)
                            or (anim.GetRotationsAttr() and anim.GetRotationsAttr().GetNumTimeSamples() > 1)
                            or (anim.GetScalesAttr() and anim.GetScalesAttr().GetNumTimeSamples() > 1)
                        ):
                            has_skel_anim = True
                    xf = UsdGeom.Xformable(p)
                    if xf and xf.TransformMightBeTimeVarying():
                        anim_xform_paths.append(str(p.GetPath()))
                    if p.IsA(UsdGeom.PointInstancer):
                        instancer = UsdGeom.PointInstancer(p)
                        if instancer.GetPositionsAttr().ValueMightBeTimeVarying() or instancer.GetOrientationsAttr().ValueMightBeTimeVarying():
                            has_point_instancer_anim = True
                    if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.BasisCurves):
                        p_str = str(p.GetPath())
                        if p_str not in skel_mesh_paths:
                            pa = UsdGeom.PointBased(p).GetPointsAttr()
                            if pa and pa.GetNumTimeSamples() >= 1:
                                anim_point_paths.append(p_str)
                anim_info = {
                    "key": anim_cache_key,
                    "has_point_instancer_anim": has_point_instancer_anim,
                    "has_skel_anim": has_skel_anim,
                    "anim_xform_paths": anim_xform_paths,
                    "anim_point_paths": anim_point_paths,
                }
                self._frame_anim_inventory = anim_info

            # Skip reading/uploading cloth meshes that are about to be stepped by clothSimStep below;
            # conversely, during Play, include any cloth meshes that gained time samples via Sim.
            skip_cloth_paths = set()
            extra_cloth_paths = []
            req_cloth_step = request.get("clothSimStep")
            try:
                import cache_edit as _ce_skip
                if isinstance(req_cloth_step, dict) and req_cloth_step.get("active"):
                    skip_cloth_paths.update(_ce_skip._CLOTH_LIVE_RUNNERS.keys())
                else:
                    known_pt_set = set(anim_info["anim_point_paths"])
                    for _cp_path in _ce_skip._CLOTH_LIVE_CACHE.keys():
                        if _cp_path not in known_pt_set:
                            extra_cloth_paths.append(_cp_path)
            except Exception:
                pass

            point_updates = []
            for p_str in (*anim_info["anim_point_paths"], *extra_cloth_paths):
                if p_str in skip_cloth_paths:
                    continue
                p = self.current_usd_stage.GetPrimAtPath(p_str)
                if p and p.IsValid():
                    pa = UsdGeom.PointBased(p).GetPointsAttr()
                    if pa:
                        pts_val = pa.Get(tc)
                        if pts_val is not None and len(pts_val) > 0:
                            point_updates.append((p_str, np.ascontiguousarray(pts_val, dtype=np.float32)))

            if not anim_info["has_point_instancer_anim"]:
                # Fast in-memory frame update: update animated xforms, skeletons, hair, and mesh points
                # directly in ovstage without tearing down or reloading the RTX scene.
                if anim_info["anim_xform_paths"]:
                    xform_map = {}
                    xf_cache = UsdGeom.XformCache(tc)
                    for xp_str in anim_info["anim_xform_paths"]:
                        xp = self.current_usd_stage.GetPrimAtPath(xp_str)
                        if xp and xp.IsValid() and xp.IsA(UsdGeom.Xformable):
                            mat, resets = xf_cache.GetLocalTransformation(xp)
                            xform_map[xp_str] = (mat, resets)
                    if xform_map:
                        self._write_ovstage_xforms(xform_map)
                if point_updates:
                    self._write_hair_points_to_ovstage(point_updates)
                if anim_info["has_skel_anim"]:
                    skel_bindings = getattr(self, "_ovrtx_skel_bindings", None)
                    if not skel_bindings and self.current_usd_stage is not None:
                        skel_bindings = self._cache_stage_skel_bindings(self.current_usd_stage, req_frame)
                    if skel_bindings:
                        self._apply_live_pose_to_ovstage(list(skel_bindings.keys()), req_frame)
                if getattr(self, "_live_ovstage_xforms", None):
                    self._write_ovstage_xforms(self._live_ovstage_xforms)
                self.last_graph_hash = graph_hash
                self.last_suffix = scene_suffix
                self.last_update_kind = (
                    "frame-live-anim"
                    if (anim_info["has_skel_anim"] or anim_info["anim_xform_paths"] or point_updates)
                    else "frame-static"
                )
                scene_changed = switched_scene = False
                if anim_info["has_skel_anim"] or anim_info["anim_xform_paths"] or point_updates:
                    camera_changed = True
            else:
                # Truly animated PointInstancer: reset and re-open at the new frame
                # (calling open_usd on an already-loaded path without reset is a no-op in ovstage).
                ovstage.population.reset_usd(self.stage)
                self._replay_viewport_snapshot(self.overlay_path, req_frame)
                # Overlay any in-memory simulated/sculpted Mesh or BasisCurves points from current_usd_stage
                # (temp_usd_path is not re-exported during fast cache_edit / cloth sim steps).
                if point_updates:
                    self._write_hair_points_to_ovstage(point_updates)
                skel_bindings = getattr(self, "_ovrtx_skel_bindings", None)
                if skel_bindings:
                    self._apply_live_pose_to_ovstage(list(skel_bindings.keys()), req_frame)
                if getattr(self, "_live_ovstage_xforms", None):
                    self._write_ovstage_xforms(self._live_ovstage_xforms)
                self.last_graph_hash = graph_hash
                self.last_suffix = scene_suffix
                self.last_update_kind = "frame-reopen"
                self._pt_spp_at_one = (render_mode == "pathTracing" and target_spp > 1)
                self._pt_max_bounces = 8
                self._pt_stall_count = 0
                scene_changed = switched_scene = False
                camera_changed = True
        elif (
            scene_changed and not needs_hair_session and not request.get("reload")
            and not request.get("clearScene") and (same_sample or reuse_procedural_frame)
            and not (graph and self.last_graph and graph.get("targetNodeId") != self.last_graph.get("targetNodeId"))
            and self._try_fast_transform_overlay(self.last_graph, graph, float(request.get("frame", 0)))
        ):
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_graph = copy.deepcopy(graph)
            self.last_update_kind = "transform-overlay"
            scene_changed = False
            camera_changed = True
        elif (
            scene_changed and not request.get("reload") and not self.live_groom_modified
            and editable_hair_id is None and graph_hash in self.stage_pool and self.last_suffix == scene_suffix
            and not (graph and self.last_graph and graph.get("targetNodeId") != self.last_graph.get("targetNodeId"))
        ):
            cached = self.stage_pool[graph_hash]
            target_postfx = resolve_graph_postfx(graph)
            prev_postfx = getattr(self, "_last_postfx_cfg", None)
            if prev_postfx == target_postfx or self._write_postfx_to_ovstage(prev_postfx, target_postfx):
                if cached["delta_path"] != self.overlay_path:
                    self._apply_material_delta_path(cached["delta_path"])
                cached_pose_pts = cached.get("initial_pose_points")
                if cached_pose_pts:
                    self._initial_pose_points = cached_pose_pts
                    self._swap_pose_overlay(cached_pose_pts, apply_changes=True)
                self._last_postfx_cfg = target_postfx
                self.current_usd_stage = cached["current_usd_stage"]
                self.last_outline_key = outline_key
                self.material_diagnostics = cached["material_diagnostics"]
                self.material_fallbacks = cached["material_fallbacks"]
                self.material_keepalive = cached["material_keepalive"]
                self.graph_stages = cached["graph_stages"]
                self.graph_stats = cached["graph_stats"]
                self.mx_rule_selections = cached.get("mx_rule_selections", {})
                self.live_poses = cached.get("live_poses", {})
                self.live_grooms = cached.get("live_grooms", {})
                self._ovrtx_skel_bindings = cached.get("ovrtx_skel_bindings")
                self._ovrtx_skel_cache = cached.get("ovrtx_skel_cache")
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.prepared_hair_node_id = None
                self.live_transforms = {}
                self.last_update_kind = "cache-hit"
                scene_changed = False
        elif (
            scene_changed
            and not request.get("reload")
            and not request.get("clearScene")
            and same_sample
            and self.stage is not None
            and self.current_usd_stage is not None
            and self.last_graph is not None
            and graph is not None
            and graph.get("targetNodeId") == self.last_graph.get("targetNodeId")
            and self._try_fast_postfx_delta(self.last_graph, graph)
        ):
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_graph = graph
            self.last_update_kind = "postfx-delta"
            scene_changed = False
        elif (
            scene_changed
            and not request.get("reload")
            and not request.get("clearScene")
            and same_sample
            and self.stage is not None
            and self.current_usd_stage is not None
            and self.last_graph is not None
            and graph is not None
            and graph.get("targetNodeId") == self.last_graph.get("targetNodeId")
            and self._try_fast_facial_groom_delta(self.last_graph, graph)
        ):
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_graph = graph
            self.last_update_kind = "facial-groom-delta"
            self._pt_spp_at_one = (render_mode == "pathTracing" and target_spp > 1)
            self._pt_stall_count = 0
            scene_changed = False
            camera_changed = True
        elif (
            scene_changed
            and not request.get("reload")
            and not request.get("clearScene")
            and self.base_layer is not None
            and self._transform_overlay_layer is None
            and same_sample
            and self.temp_usd_path
            and self.current_usd_stage is not None
            and self.last_graph is not None
            and graph is not None
            and graph.get("targetNodeId") == self.last_graph.get("targetNodeId")
            and self._try_fast_hair_delta(self.last_graph, graph, float(request.get("frame", 0)), editable_hair_id)
        ):
            self.last_outline_key = outline_key
            self.last_graph_hash = graph_hash
            self.last_static_scene_key = static_scene_key
            self.last_graph = graph
            self.prepared_hair_node_id = editable_hair_id
            self.last_update_kind = "hair-delta"
            scene_changed = False
        elif (
            scene_changed
            and not needs_hair_session
            and not request.get("reload")
            and self.base_layer is not None
            and self._transform_overlay_layer is None
            and (same_sample or reuse_procedural_frame)
            and self.temp_usd_path
            and self.current_usd_stage is not None
            and self.last_graph is not None
            and graph is not None
            and graph.get("targetNodeId") == self.last_graph.get("targetNodeId")
        ):
            if (same_sample and not size_changed and editable_hair_id is None and not self.live_groom_modified
                  and not request.get("clearScene")
                  and self._try_fast_globalskin_makeup(self.last_graph, graph, float(request.get('frame', 0)))):
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "stage-diff-sync"
                scene_changed = False
                camera_changed = True
            elif (light_delta := (None if self.live_groom_modified else self._try_fast_light_delta(self.last_graph, graph, up_axis=up_axis))) is not None:
                delta_path = self._apply_material_delta(light_delta)
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "light-delta-fast"
                self.stage_pool[graph_hash] = {
                    "delta_path": delta_path,
                    "current_usd_stage": self.current_usd_stage,
                    "material_diagnostics": self.material_diagnostics,
                    "material_fallbacks": self.material_fallbacks,
                    "material_keepalive": self.material_keepalive,
                    "graph_stages": self.graph_stages,
                    "graph_stats": self.graph_stats,
                    "mx_rule_selections": self.mx_rule_selections,
                    "live_poses": getattr(self, "live_poses", {}),
                    "live_grooms": getattr(self, "live_grooms", {}),
                    "ovrtx_skel_bindings": getattr(self, "_ovrtx_skel_bindings", None),
                    "ovrtx_skel_cache": getattr(self, "_ovrtx_skel_cache", None),
                    "initial_pose_points": getattr(self, "_initial_pose_points", None),
                }
                scene_changed = False
            elif (material_update := (None if self.live_groom_modified else self._try_apply_fast_materialx_delta(self.last_graph, graph))) is not None:
                delta_path, fast_texture_update = material_update
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "material-delta-fast"
                self.stage_pool[graph_hash] = {
                    "delta_path": delta_path,
                    "current_usd_stage": self.current_usd_stage,
                    "material_diagnostics": self.material_diagnostics,
                    "material_fallbacks": self.material_fallbacks,
                    "material_keepalive": self.material_keepalive,
                    "graph_stages": self.graph_stages,
                    "graph_stats": self.graph_stats,
                    "mx_rule_selections": self.mx_rule_selections,
                    "live_poses": getattr(self, "live_poses", {}),
                    "live_grooms": getattr(self, "live_grooms", {}),
                    "ovrtx_skel_bindings": getattr(self, "_ovrtx_skel_bindings", None),
                    "ovrtx_skel_cache": getattr(self, "_ovrtx_skel_cache", None),
                    "initial_pose_points": getattr(self, "_initial_pose_points", None),
                }
                scene_changed = False
            elif same_sample and self._try_fast_cache_edit_delta(self.last_graph, graph, float(request.get("frame", 0))):
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "cache-delta"
                scene_changed = False
                camera_changed = True
            elif same_sample and self._try_fast_pose_delta(self.last_graph, graph, float(request.get("frame", 0))):
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "pose-delta"
                scene_changed = False
                camera_changed = True
            elif same_sample and self._try_fast_groom_delta(self.last_graph, graph, float(request.get("frame", 0))):
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "groom-xform-delta"
                scene_changed = False
                camera_changed = True
        if reuse_procedural_frame and not scene_changed and self.last_update_kind in (
            "transform-overlay", "light-delta-fast", "material-delta-fast",
        ):
            self.last_suffix = scene_suffix
            # Keep only the current playback overlay. Each evaluated frame has a
            # different graph hash and retaining them would grow the cache on playback.
            current = self.stage_pool.pop(graph_hash, None)
            obsolete_paths = {entry.get("delta_path") for entry in self.stage_pool.values()}
            self.stage_pool.clear()
            if current is not None:
                self.stage_pool[graph_hash] = current
            for path in obsolete_paths | {previous_delta_path}:
                if path and path not in (self.overlay_path, self.temp_usd_path):
                    self._delete_snapshot(path)
        precompiled_stage_bundle = None
        if (
            scene_changed
            and graph
            and self.stage is not None
            and self.temp_usd_path
            and getattr(self, "_sync_engine", None) is not None
            and self._sync_engine.has_baseline()
            and not (self.last_graph and graph.get("targetNodeId") != self.last_graph.get("targetNodeId"))
            and not request.get("reload")
            and not request.get("clearScene")
            and not size_changed
            and not requires_flatten_approval
            and editable_hair_id is None
            and self._transform_overlay_layer is None
        ):
            target_label = _graph_target_label(graph)
            phase(f"compiling USD graph ({target_label})" if target_label else "compiling USD graph", timeout=300)
            _sync_mx = {}
            _sync_live_poses = {}
            _sync_live_grooms = {}
            _sync_live_xforms = {}
            _sync_stage, _sync_stages, _sync_stats = usd_graph.compile_graph(
                graph,
                False,
                frame=float(request.get('frame', 0)),
                live_poses=_sync_live_poses,
                live_grooms=_sync_live_grooms,
                live_transforms=_sync_live_xforms,
                mx_selections_out=_sync_mx,
                interactive_hair=False,
                reload_node_id=request.get("reloadNodeId"),
            )
            _sync_preview = usd_graph.open_hair_preview_stage(_sync_stage, graph)
            if _sync_preview != _sync_stage:
                _sync_stages.append(_sync_stage)
                _sync_stage = _sync_preview
            _sync_sample = float(request.get("frame", 0))
            _sync_mdl_library = Path(ovrtx.__file__).resolve().parent / "bin" / "library" / "mdl"
            _sync_stage, _sync_fog_keep = fog.prepare_rtx_preview(_sync_stage, _sync_mdl_library, _sync_sample)
            _sync_stages.extend(_sync_fog_keep)
            _orient_rtx_domes(_sync_stage, up_axis)
            if self._try_unified_stage_diff_sync(
                _sync_stage,
                graph,
                request,
                _sync_mx,
                outline_key,
                graph_hash,
                static_scene_key,
                scene_suffix,
                editable_hair_id,
                size_changed,
            ):
                self.graph_stages = _sync_stages
                self.graph_stats = _sync_stats
                self.live_poses = _sync_live_poses
                self.live_grooms = _sync_live_grooms
                self.live_transforms = _sync_live_xforms
                scene_changed = False
                if self.last_update_kind != "stage-diff-noop":
                    camera_changed = True
            else:
                precompiled_stage_bundle = (
                    _sync_stage,
                    _sync_stages,
                    _sync_stats,
                    _sync_mx,
                    _sync_live_poses,
                    _sync_live_grooms,
                    _sync_live_xforms,
                )

        if scene_changed or not self.temp_usd_path:
            if requires_flatten_approval:
                if request.get("reload") or request.get("clearScene"):
                    flatten_diagnostics.append("The preview was requested with a reload or cache reset.")
                elif not self.temp_usd_path:
                    flatten_diagnostics.append("This viewport has no prepared RTX scene.")
                elif needs_hair_session:
                    flatten_diagnostics.append("The selected Hair node needs a new editing session.")
                else:
                    if (graph or {}).get("targetNodeId") != (self.last_graph or {}).get("targetNodeId"):
                        flatten_diagnostics.append("The preview target changed.")
                    elif scene_suffix != self.last_suffix:
                        flatten_diagnostics.append("The frame or scene settings changed.")
                    elif switched_scene:
                        flatten_diagnostics.append("The graph or source changed.")
                    if size_changed:
                        flatten_diagnostics.append("The viewport dimensions changed.")
                flatten_diagnostics.append("No reusable flattened snapshot is available for this request.")
                raise RuntimeError(
                    "RTX_PREVIEW_FLATTEN_CONFIRMATION_REQUIRED\n" + "\n".join(flatten_diagnostics)
                )
            if prepared_key is None:
                prepared_key = self._prepared_preview_key(graph, graph_hash, request, width, height)
            target_label = _graph_target_label(graph)
            phase(f"compiling USD graph ({target_label})" if target_label else "compiling USD graph", timeout=300)
            compiled_mx_selections = {}
            self.live_poses = {}
            self.live_grooms = {}
            self.live_transforms = {}
            self._transform_overlay_layer = None
            self._live_ovstage_xforms = {}
            self._ovrtx_skel_bindings = None
            if precompiled_stage_bundle is not None:
                (
                    stage,
                    self.graph_stages,
                    self.graph_stats,
                    compiled_mx_selections,
                    self.live_poses,
                    self.live_grooms,
                    self.live_transforms,
                ) = precompiled_stage_bundle
            elif graph:
                stage, self.graph_stages, self.graph_stats = usd_graph.compile_graph(
                    graph, request.get("reload", False), frame=float(request.get("frame", 0)),
                    live_poses=self.live_poses, live_grooms=self.live_grooms,
                    live_transforms=self.live_transforms,
                    mx_selections_out=compiled_mx_selections,
                    interactive_hair=editable_hair_id is not None,
                    reload_node_id=request.get("reloadNodeId"),
                )
                preview = usd_graph.open_hair_preview_stage(stage, graph)
                if preview != stage:
                    self.graph_stages.append(stage)
                    stage = preview
            elif stage_path and os.path.isfile(stage_path):
                source = Usd.Stage.Open(stage_path)
                if source is None: raise ValueError("Unable to open USD stage")
                wrap_layer = Sdf.Layer.CreateAnonymous("ovrtx_source_wrap.usda")
                wrap_layer.subLayerPaths.append(os.path.abspath(stage_path))
                stage = Usd.Stage.Open(wrap_layer)
                display_mat = Gf.Matrix4d(1)
                comp = request.get("comparison")
                if isinstance(comp, str):
                    try:
                        comp = json.loads(comp)
                    except Exception:
                        comp = None
                used_comparison = False
                if isinstance(comp, dict) and comp.get("handoff"):
                    mat = comp.get("inverse")
                    if (
                        isinstance(mat, list)
                        and len(mat) == 4
                        and all(isinstance(r, list) and len(r) == 4 for r in mat)
                    ):
                        cand = Gf.Matrix4d(*[float(v) for r in mat for v in r])
                        if abs(cand.GetDeterminant()) >= 1e-100:
                            display_mat = cand
                            used_comparison = True
                if not used_comparison:
                    rot = Gf.Matrix4d(1)
                    if UsdGeom.GetStageUpAxis(source) == UsdGeom.Tokens.z:
                        rot.SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), -90))
                    mpu = float(UsdGeom.GetStageMetersPerUnit(source) or 1.0)
                    if mpu <= 0.0:
                        mpu = 1.0
                    display_mat = Gf.Matrix4d().SetScale(mpu) * rot
                if display_mat != Gf.Matrix4d(1):
                    stage.SetEditTarget(wrap_layer)
                    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
                    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                    for root_child in stage.GetPseudoRoot().GetChildren():
                        if root_child.IsA(UsdGeom.Xformable):
                            xf = UsdGeom.Xformable(root_child)
                            existing_ops = list(xf.GetOrderedXformOps())
                            conv_op = xf.AddTransformOp(opSuffix="displayConvert")
                            conv_op.Set(display_mat)
                            xf.SetXformOpOrder([conv_op] + existing_ops)
                self.graph_stages = [source, wrap_layer]
                self.graph_stats = None
            else:
                raise ValueError("A valid USD graph or stage path is required for Omniverse RTX rendering")

            self.prepared_hair_node_id = editable_hair_id
            phase("checking shader assets")
            sample = float(request.get("frame", 0))
            mdl_bin = Path(ovrtx.__file__).resolve().parent / "bin"
            mdl_library = mdl_bin / "library" / "mdl"
            stage, fog_keepalive = fog.prepare_rtx_preview(stage, mdl_library, sample)
            _orient_rtx_domes(stage, up_axis)
            self.graph_stages.extend(fog_keepalive)
            # Referenced projects carry their composed Fog shading in USD, so
            # the outer graph may contain a rendered volume without a Fog node.
            has_fog_volumes = any(
                p.HasAttribute('sublayer:fog:sourceVolume') or p.HasAttribute('sublayer:fog:proceduralVolume')
                for p in stage.GetPseudoRoot().GetChildren()
            )
            scratch_root = Path(os.environ.get("ORCHFLOW_OVRTX_SCRATCH") or (tempfile.gettempdir() + "/orchflow_ovrtx_scratch"))
            shader_files = set() if prepared_key is not None else None
            self.material_diagnostics, issues = audit_stage_shaders(
                stage, sample, (mdl_bin / "mdl", mdl_library, mdl_library / "Base", scratch_root),
                referenced_files=shader_files,
            )
            self.material_fallbacks = []
            _pre_fallback_stage = stage
            mode = request.get("materials", "auto")
            if mode in ("auto", "solid") and (self.material_diagnostics or issues):
                phase("applying selective material fallback", timeout=180)
                preserve_mdl_preview(stage, self.material_diagnostics, issues)
                stage, self.material_keepalive, self.material_fallbacks = selective_material_preview(
                    stage, self.material_diagnostics, sample, issues, sparse=True)
                _orient_rtx_domes(stage, up_axis)
                if live_hair_preview:
                    stage.SetEditTarget(stage.GetSessionLayer())
            elif mode == "scene" and (self.material_diagnostics or issues):
                raise ValueError("NVIDIA source materials contain unresolved shader assets or invalid inputs; use Auto or repair their links")

            # Ensure default studio lights only when no scene lights exist and no Light/HDRI node is in the active subgraph
            using_default_lights = _stage_needs_default_lights(stage, graph)
            if using_default_lights:
                # A bright camera-visible dome washes out scattering when it is
                # the backdrop for a standalone VDB. Keep a directional key
                # for scattering and use a dimmer dome in that preview only.
                volume_preview = render_mode == 'pathTracing' and has_fog_volumes
                volume_only = volume_preview and not any(
                    p.IsA(UsdGeom.Gprim) and p.GetTypeName() != 'Volume'
                    and not p.HasAttribute('sublayer:fog:sourceVolume')
                    for p in stage.Traverse(Usd.TraverseInstanceProxies())
                )
                _author_default_lights(stage, volume_only=volume_only)
            else:
                def_prim = stage.GetPrimAtPath('/Render/DefaultLights')
                if def_prim and def_prim.IsValid():
                    stage.OverridePrim(Sdf.Path('/Render/DefaultLights')).SetActive(False)

            # Define / update Cameras (perspective + orthographic)
            cam = UsdGeom.Camera.Define(stage, "/Render/Camera")
            cam.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
            cam.CreateClippingRangeAttr().Set((0.1, 100000.0))
            ortho_cam = UsdGeom.Camera.Define(stage, "/Render/OrthoCamera")
            ortho_cam.CreateProjectionAttr().Set(UsdGeom.Tokens.orthographic)
            ortho_cam.CreateClippingRangeAttr().Set((0.1, 100000.0))

            var = UsdRender.Var.Define(stage, "/Render/RenderVar_LdrColor")
            var.CreateSourceNameAttr().Set("LdrColor")
            var.CreateDataTypeAttr().Set("color4f")

            postfx_cfg = resolve_graph_postfx(graph)
            dof_enabled = bool(request.get("dofEnabled", False))
            if render_mode == "realtime":
                self._pt_spp_at_one = False
            else:
                spp_per_iter = max(1, int(request.get("samples", 1)))
                self._pt_spp_at_one = target_spp > 1
                self._pt_max_bounces = 8

            # Define / update RenderProducts for both projections so toggling Persp/Ortho is instant
            for prod_path, cam_target, prod_dof in (
                ("/Render/RenderProduct_Viewport", "/Render/Camera", dof_enabled),
                ("/Render/RenderProduct_ViewportOrtho", "/Render/OrthoCamera", False),
            ):
                product = UsdRender.Product.Define(stage, prod_path)
                product.CreateResolutionAttr().Set(Gf.Vec2i(width, height))
                product.CreatePixelAspectRatioAttr().Set(1.0)
                product.CreateAspectRatioConformPolicyAttr().Set("adjustApertureHeight")
                product.CreateCameraRel().SetTargets([cam_target])
                product_prim = product.GetPrim()
                product_prim.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token, custom=False).Set(_RENDER_MODES[render_mode])
                product_prim.CreateAttribute("omni:rtx:post:dof:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(prod_dof)
                product_prim.CreateAttribute("omni:rtx:post:dof:overrideEnabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
                if render_mode == "realtime":
                    product_prim.CreateAttribute("omni:rtx:post:aa:op", Sdf.ValueTypeNames.Token, custom=False).Set("dlss")
                    product_prim.CreateAttribute("omni:rtx:post:dlss:execMode", Sdf.ValueTypeNames.Token, custom=False).Set("quality")
                    product_prim.CreateAttribute("omni:rtx:rt:sss:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(True)
                    product_prim.CreateAttribute("omni:rtx:translucency:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(True)
                    product_prim.CreateAttribute("omni:rtx:translucency:maxRefractionBounces", Sdf.ValueTypeNames.Int, custom=False).Set(8)
                    product_prim.CreateAttribute("omni:rtx:raytracing:fractionalCutoutOpacity", Sdf.ValueTypeNames.Bool, custom=False).Set(True)
                else:
                    product_prim.CreateAttribute("omni:rtx:post:aa:op", Sdf.ValueTypeNames.Token, custom=False).Set("none")
                    product_prim.CreateAttribute("omni:rtx:pt:dlss:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
                    product_prim.CreateAttribute("omni:rtx:pt:denoising:enabled", Sdf.ValueTypeNames.Bool, custom=False).Set(True)
                    product_prim.CreateAttribute("omni:rtx:pt:denoising:optix:temporal", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
                    product_prim.CreateAttribute("omni:rtx:pt:limits:maxBounces", Sdf.ValueTypeNames.UInt, custom=False).Set(8)
                    product_prim.CreateAttribute("omni:rtx:pt:samplesPerIteration", Sdf.ValueTypeNames.Int, custom=False).Set(spp_per_iter)
                    product_prim.CreateAttribute("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt, custom=False).Set(1)
                apply_postfx_to_render_product(product_prim, postfx_cfg if postfx_cfg is not None else {})
                fog.apply_atmosphere(product_prim, fog_cfg, up_axis, has_fog_volumes)
                product.CreateOrderedVarsRel().SetTargets(["/Render/RenderVar_LdrColor"])

            previous_path = self.temp_usd_path
            # Incremental path: when only material networks/bindings differ from what ovstage
            # already holds, apply them as a small delta reference. The renderer, ovstage,
            # uploaded geometry and camera all stay alive; ovrtx restarts accumulation itself.
            # Prevent transmissive shells from casting opaque shadows inward
            # in Realtime RTX (and thick dielectrics in PT). Note: thin_walled surfaces in PathTracing already pass
            # light physically without doNotCastShadows (which would double-light them).
            from pxr import UsdShade
            mat_trans_cache = {}
            for prim in stage.Traverse():
                if prim.IsInstanceProxy():
                    continue
                if prim.IsA(UsdGeom.Mesh):
                    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                    if not mat:
                        continue
                    mat_path = mat.GetPath()
                    cached_flags = mat_trans_cache.get(mat_path)
                    if cached_flags is None:
                        is_transmissive = False
                        is_thin_walled = False
                        for sp in Usd.PrimRange(mat.GetPrim()):
                            if not sp.IsA(UsdShade.Shader):
                                continue
                            sh = UsdShade.Shader(sp)
                            tr_inp = sh.GetInput("transmission")
                            if tr_inp and (tr_inp.Get() or 0) > 0.5:
                                is_transmissive = True
                            tw_inp = sh.GetInput("thin_walled")
                            if tw_inp and bool(tw_inp.Get()):
                                is_thin_walled = True
                        cached_flags = (is_transmissive, is_thin_walled)
                        mat_trans_cache[mat_path] = cached_flags
                    is_transmissive, is_thin_walled = cached_flags
                    if is_transmissive and (render_mode == "realtime" or not is_thin_walled):
                        UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)
            target_label = _graph_target_label(graph)
            phase(f"flattening USD preview ({target_label})" if target_label else "flattening private USD preview")
            fog.sync_preview_visibility(stage, sample)
            bake_layer = self._bake_stage_skel_for_ovstage(stage, sample)
            try:
                flat = stage.Flatten()
                fog.exclude_replaced_volumes_from_rtx_snapshot(stage, flat)
                _use_background_plane_preview_surfaces(flat)
                _use_generated_normals_for_closed_blender_meshes(flat)
                if bake_layer is not None:
                    self._strip_skel_from_flat(flat)
            finally:
                if bake_layer is not None:
                    bake_layer.Clear()
                    try:
                        stage.GetSessionLayer().subLayerPaths.remove(bake_layer.identifier)
                    except Exception:
                        pass
            incremental = False
            delta_path = None
            prev_postfx_cfg = getattr(self, "_last_postfx_cfg", None)
            postfx_tokens_same = (
                dict(_POSTFX_DEFAULTS, **(prev_postfx_cfg or {})).get("tonemapOperator") == dict(_POSTFX_DEFAULTS, **(postfx_cfg or {})).get("tonemapOperator")
                and dict(_POSTFX_DEFAULTS, **(prev_postfx_cfg or {})).get("tonemapColorMode") == dict(_POSTFX_DEFAULTS, **(postfx_cfg or {})).get("tonemapColorMode")
                and dict(_POSTFX_DEFAULTS, **(prev_postfx_cfg or {})).get("autoExposureHistogramFilter") == dict(_POSTFX_DEFAULTS, **(postfx_cfg or {})).get("autoExposureHistogramFilter")
            )
            def _facial_changed(g1, g2):
                if not isinstance(g1, dict) or not isinstance(g2, dict):
                    return False
                m1 = {n.get("id"): (n.get("hair") or {}) for n in (g1.get("nodes") or []) if isinstance(n, dict) and n.get("operation") == "hair"}
                m2 = {n.get("id"): (n.get("hair") or {}) for n in (g2.get("nodes") or []) if isinstance(n, dict) and n.get("operation") == "hair"}
                if set(m1.keys()) != set(m2.keys()):
                    return True
                for k in m1:
                    for fk in ("eyebrow", "eyelash", "hairLocks"):
                        if m1[k].get(fk) != m2[k].get(fk):
                            return True
                return False

            def _metahuman_changed(g1, g2):
                if not isinstance(g1, dict) or not isinstance(g2, dict):
                    return False
                m1 = {n.get("id"): n for n in (g1.get("nodes") or []) if isinstance(n, dict) and n.get("operation") == "metahuman"}
                m2 = {n.get("id"): n for n in (g2.get("nodes") or []) if isinstance(n, dict) and n.get("operation") == "metahuman"}
                return m1 != m2

            def _character_changed(g1, g2):
                if not isinstance(g1, dict) or not isinstance(g2, dict):
                    return False
                c1 = {n.get("id"): (n.get("character") or {}) for n in (g1.get("nodes") or []) if isinstance(n, dict) and n.get("operation") == "character"}
                c2 = {n.get("id"): (n.get("character") or {}) for n in (g2.get("nodes") or []) if isinstance(n, dict) and n.get("operation") == "character"}
                return c1 != c2

            if (not self.live_groom_modified and self.base_layer is not None and self.last_suffix == scene_suffix and previous_path
                    and self.current_usd_stage is not None and not request.get("reload") and postfx_tokens_same and not _metahuman_changed(self.last_graph, graph) and not _facial_changed(self.last_graph, graph) and not _character_changed(self.last_graph, graph)):
                phase("diffing material changes")
                delta = ovrtx_material_delta.plan(self.base_layer, flat)
                if delta is not None:
                    try:
                        delta_path = self._apply_material_delta(delta)
                        if getattr(self, "_initial_pose_points", None):
                            self._swap_pose_overlay(self._initial_pose_points, apply_changes=True)
                        if prev_postfx_cfg != postfx_cfg:
                            if not self._write_postfx_to_ovstage(prev_postfx_cfg, postfx_cfg):
                                raise RuntimeError("PostFX live attribute sync failed")
                        self._last_postfx_cfg = postfx_cfg
                        incremental = True
                    except Exception as error:
                        sys.stderr.write(f"Ovrtx incremental material update failed; rebuilding scene: {error}\n")
            if incremental:
                if size_changed and self.last_width is not None:
                    self._resize_populated_stage(width, height, render_mode == "pathTracing" and target_spp > 1)
                    self.last_width, self.last_height = width, height
                    size_changed = False
                    camera_changed = True
                self.current_usd_stage = stage
                self.mx_rule_selections = compiled_mx_selections
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_update_kind = "material-delta"
                self.stage_pool[graph_hash] = {
                    "delta_path": delta_path,
                    "current_usd_stage": stage,
                    "material_diagnostics": self.material_diagnostics,
                    "material_fallbacks": self.material_fallbacks,
                    "material_keepalive": self.material_keepalive,
                    "graph_stages": self.graph_stages,
                    "graph_stats": self.graph_stats,
                    "mx_rule_selections": self.mx_rule_selections,
                    "live_poses": getattr(self, "live_poses", {}),
                    "live_grooms": getattr(self, "live_grooms", {}),
                    "ovrtx_skel_bindings": getattr(self, "_ovrtx_skel_bindings", None),
                    "ovrtx_skel_cache": getattr(self, "_ovrtx_skel_cache", None),
                    "initial_pose_points": getattr(self, "_initial_pose_points", None),
                }
            else:
                base_key = None
                if graph:
                    base_nodes = [
                        n for n in graph.get("nodes", [])
                        if (n.get("operation") or (n.get("data") or {}).get("operation"))
                        in ("source", "blender", "application", "substance_painter", "marvelous_designer", "metahuman")
                    ]
                    if base_nodes:
                        base_key = json.dumps(base_nodes, sort_keys=True) + scene_suffix
                preserve_camera = (
                    not request.get("reload")
                    and base_key is not None
                    and base_key == self.last_base_key
                    and hasattr(self, "scene_camera_anchor")
                )
                self.last_base_key = base_key
                self.last_update_kind = "full-rebuild"
                self.live_groom_modified = False
                if not preserve_camera:
                    self.scene_camera_anchor = (
                        ViewportFramer.compute_camera_bounds(stage, None, Usd.TimeCode(sample))
                        or (Gf.Vec3d(0), 1.0)
                    )
                flat_stage = Usd.Stage.Open(flat)
                self.current_usd_stage = stage
                self._update_camera(flat_stage, request, width, height)
                target_label = _graph_target_label(graph)
                phase(f"writing preview snapshot ({target_label})" if target_label else "writing temporary preview snapshot")
                new_usd_path = export_preview_snapshot(flat)
                prev_default_lights = getattr(self, "_last_using_default_lights", None)
                lighting_mode_changed = prev_default_lights is not None and prev_default_lights != using_default_lights
                self._populate_prepared_preview(
                    new_usd_path,
                    stage,
                    request,
                    size_changed,
                    retain=prepared_key is not None and not lighting_mode_changed,
                    reset_renderer=lighting_mode_changed,
                )
                self._last_using_default_lights = using_default_lights
                self.current_usd_stage = stage
                self._capture_sync_baseline(sample, stage_override=_pre_fallback_stage)
                full_rtx_this_frame = True
                self._full_rtx_count = getattr(self, "_full_rtx_count", 0) + 1
                if request.get("clearScene"):
                    _rtx_reason = "Clear scene"
                elif request.get("reload"):
                    _rnode = request.get("reloadNodeId")
                    _rtx_reason = f"Explicit reload ({_rnode})" if _rnode else "Explicit reload"
                elif not previous_path:
                    _rtx_reason = "Initial RTX scene load"
                elif size_changed:
                    _rtx_reason = f"Viewport resized ({width}x{height})"
                elif editable_hair_id is not None:
                    _rtx_reason = "Interactive hair editing session"
                elif getattr(self, "_last_sync_fallback_reason", None):
                    _rtx_reason = self._last_sync_fallback_reason
                elif self._transform_overlay_layer is not None:
                    _rtx_reason = "Transform overlay flushed"
                else:
                    _rtx_reason = f"Graph rebuild ({_graph_target_label(graph) or 'target'})"
                self._last_full_rtx_reason = _rtx_reason
                self.base_layer = flat
                self._last_postfx_cfg = postfx_cfg
                self._last_fog_state = (fog_cfg, up_axis, has_fog_volumes)
                self.mx_rule_selections = compiled_mx_selections
                self.last_suffix = scene_suffix
                self.current_usd_stage = stage
                self.last_outline_key = outline_key
                self.last_graph_hash = graph_hash
                self.last_static_scene_key = static_scene_key
                self.last_graph = graph
                self.last_width = width
                self.last_height = height
                self.stage_pool[graph_hash] = {
                    "delta_path": None,
                    "current_usd_stage": stage,
                    "material_diagnostics": self.material_diagnostics,
                    "material_fallbacks": self.material_fallbacks,
                    "material_keepalive": self.material_keepalive,
                    "graph_stages": self.graph_stages,
                    "graph_stats": self.graph_stats,
                    "mx_rule_selections": self.mx_rule_selections,
                    "live_poses": getattr(self, "live_poses", {}),
                    "live_grooms": getattr(self, "live_grooms", {}),
                    "ovrtx_skel_bindings": getattr(self, "_ovrtx_skel_bindings", None),
                    "ovrtx_skel_cache": getattr(self, "_ovrtx_skel_cache", None),
                    "initial_pose_points": getattr(self, "_initial_pose_points", None),
                }
                self._remember_prepared_preview(prepared_key, new_usd_path, stage, flat, graph_hash, postfx_cfg, shader_files)

        live_pose = request.get("livePose")
        live_pose_bones = None
        if isinstance(live_pose, dict) and self.current_usd_stage is not None and self.stage is not None:
            from pxr import UsdSkel, Vt
            lp_node = live_pose.get("nodeId")
            lp_entry = live_pose.get("entryId")
            lp_skel = live_pose.get("skeletonPath")
            lp_joints = live_pose.get("joints")
            if not isinstance(lp_joints, list):
                lp_idx = live_pose.get("jointIndex")
                lp_base = live_pose.get("baseRotation")
                lp_off = live_pose.get("rotationOffset")
                if (
                    isinstance(lp_idx, int)
                    and isinstance(lp_base, list) and len(lp_base) == 4
                    and isinstance(lp_off, list) and len(lp_off) == 3
                ):
                    lp_joints = [{
                        "jointIndex": lp_idx,
                        "baseRotation": lp_base,
                        "rotationOffset": lp_off,
                        "baseTranslation": live_pose.get("baseTranslation"),
                        "translationOffset": live_pose.get("translationOffset"),
                    }]
                else:
                    lp_joints = []
            targets = getattr(self, "live_poses", {}).get(lp_node) if lp_node else None
            req_frame = float(request.get("frame", 0))
            if targets and lp_joints:
                for _row_id, t_entry_id, t_skel_path, output in targets:
                    if t_entry_id == lp_entry and t_skel_path == lp_skel:
                        rot_attr = output.GetRotationsAttr()
                        trans_attr = output.GetTranslationsAttr()
                        rots = list(rot_attr.Get() or [])
                        trans = list(trans_attr.Get() or [])
                        changed_rot = False
                        changed_trans = False
                        for item in lp_joints:
                            if not isinstance(item, dict):
                                continue
                            j_idx = item.get("jointIndex")
                            if not isinstance(j_idx, int):
                                continue
                            j_base = item.get("baseRotation")
                            j_off = item.get("rotationOffset")
                            if (
                                0 <= j_idx < len(rots)
                                and isinstance(j_base, list) and len(j_base) == 4
                                and isinstance(j_off, list) and len(j_off) == 3
                            ):
                                base = Gf.Rotation(Gf.Quatd(float(j_base[0]), Gf.Vec3d(float(j_base[1]), float(j_base[2]), float(j_base[3]))))
                                offset = (
                                    Gf.Rotation(Gf.Vec3d(1, 0, 0), float(j_off[0]))
                                    * Gf.Rotation(Gf.Vec3d(0, 1, 0), float(j_off[1]))
                                    * Gf.Rotation(Gf.Vec3d(0, 0, 1), float(j_off[2]))
                                )
                                qd = (offset * base).GetQuat()
                                im = qd.GetImaginary()
                                rots[j_idx] = Gf.Quatf(float(qd.GetReal()), float(im[0]), float(im[1]), float(im[2]))
                                changed_rot = True
                            t_base = item.get("baseTranslation")
                            t_off = item.get("translationOffset")
                            if (
                                0 <= j_idx < len(trans)
                                and isinstance(t_base, list) and len(t_base) == 3
                                and isinstance(t_off, list) and len(t_off) == 3
                            ):
                                trans[j_idx] = Gf.Vec3f(
                                    float(t_base[0]) + float(t_off[0]),
                                    float(t_base[1]) + float(t_off[1]),
                                    float(t_base[2]) + float(t_off[2]),
                                )
                                changed_trans = True
                        if changed_rot or changed_trans:
                            out_stage = output.GetPrim().GetStage()
                            with Usd.EditContext(out_stage, out_stage.GetRootLayer()):
                                if changed_trans:
                                    trans_attr.Set(Vt.Vec3fArray(trans))
                                if changed_rot:
                                    rot_arr = Vt.QuatfArray(rots)
                                    rot_attr.Clear()
                                    rot_attr.Set(rot_arr)
                                    rot_attr.Set(rot_arr, Usd.TimeCode(req_frame))
                                    rot_attr.Set(rot_arr, Usd.TimeCode(req_frame + 1e-4))
                                import pose_node as _pn
                                _pn.apply_body_riglogic_to_anim(output, self.current_usd_stage.GetPrimAtPath(lp_skel), req_frame)
                            self._apply_live_pose_to_ovstage([lp_skel], req_frame)
                            camera_changed = True
                            self.last_update_kind = "live-pose"
                            bindings = getattr(self, "_ovrtx_skel_bindings", None) or {}
                            entry = bindings.get(lp_skel)
                            skel_prim = self.current_usd_stage.GetPrimAtPath(lp_skel)
                            if entry and skel_prim and skel_prim.IsValid():
                                sq, _meshes = entry
                                w = UsdGeom.XformCache(req_frame).GetLocalToWorldTransform(skel_prim)
                                wmats = [m * w for m in sq.ComputeJointSkelTransforms(req_frame)]
                                live_pose_bones = {
                                    "worldPoints": [list(wm.ExtractTranslation()) for wm in wmats],
                                    "worldAxes": [
                                        [
                                            list(wm.TransformDir(Gf.Vec3d(1, 0, 0)).GetNormalized()),
                                            list(wm.TransformDir(Gf.Vec3d(0, 1, 0)).GetNormalized()),
                                            list(wm.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()),
                                        ]
                                        for wm in wmats
                                    ],
                                }
                        break

        # Explicit frame-by-frame cloth simulation step (triggered only by the Simulate button, never Play)
        cloth_sim_step = request.get("clothSimStep")
        if (
            isinstance(cloth_sim_step, dict)
            and cloth_sim_step.get("active")
            and self.current_usd_stage is not None
            and self.stage is not None
        ):
            active_graph = graph or self.last_graph
            if isinstance(active_graph, dict):
                import cache_edit as _ce

                sim_frame = int(round(float(request.get("frame", 0))))
                origin_frame = cloth_sim_step.get("originFrame")
                reset_sim = bool(cloth_sim_step.get("reset", False))
                all_sim_updates = []
                for n in active_graph.get("nodes") or []:
                    if n.get("operation") == "cache_edit":
                        ce_cfg = n.get("cacheEdit")
                        if isinstance(ce_cfg, dict):
                            ups = _ce.step_cloth_simulation(
                                self.current_usd_stage,
                                ce_cfg,
                                sim_frame,
                                origin_frame=origin_frame,
                                reset=reset_sim,
                                session_id=cloth_sim_step.get("session"),
                            )
                            if ups:
                                all_sim_updates.extend(ups)
                if all_sim_updates:
                    self._write_hair_points_to_ovstage(all_sim_updates)
                    self._invalidate_stage_pool_entries()
                    self.last_update_kind = "cloth-sim-step"
                    camera_changed = True

        # Live MD-style fixed-frame cloth physics (runs continuously without advancing timeline + supports mouse pull)
        cloth_live_step = request.get("clothLiveStep")
        if (
            isinstance(cloth_live_step, dict)
            and cloth_live_step.get("active")
            and self.current_usd_stage is not None
            and self.stage is not None
        ):
            active_graph = graph or self.last_graph
            if isinstance(active_graph, dict):
                import cache_edit as _ce

                live_frame = int(round(float(request.get("frame", 0))))
                live_reset = bool(cloth_live_step.get("reset", False))
                live_commit = bool(cloth_live_step.get("commit", False))
                mouse_pull = cloth_live_step.get("mousePull")
                cam_b = getattr(self, "last_camera_basis", None)
                all_live_updates = []
                for n in active_graph.get("nodes") or []:
                    if n.get("operation") == "cache_edit":
                        ce_cfg = n.get("cacheEdit")
                        if isinstance(ce_cfg, dict):
                            ups = _ce.step_cloth_live_physics(
                                self.current_usd_stage,
                                ce_cfg,
                                live_frame,
                                mouse_pull=mouse_pull,
                                cam_basis=cam_b,
                                reset=live_reset,
                                commit=live_commit,
                            )
                            if ups:
                                all_live_updates.extend(ups)
                if all_live_updates:
                    self._write_hair_points_to_ovstage(all_live_updates)
                    self._invalidate_stage_pool_entries()
                    self.last_update_kind = "cloth-live-step"
                    camera_changed = True

        release_brush = request.get("hairBrush")
        unchanged_brush_release = (
            isinstance(release_brush, dict) and release_brush.get("commitUsd") and release_brush.get("settleOnly")
            and self.last_brush_upload is not None
            and self.last_brush_upload[0] == (self.stage, self.current_usd_stage, self.ordinal)
            and self.last_brush_frame is not None
            and self.last_brush_frame[0] == usd_graph.groom_frame_view(request)
        )
        if size_changed and not scene_changed and self.last_width is not None:
            try:
                self._resize_populated_stage(width, height, render_mode == "pathTracing" and target_spp > 1)
            except Exception:
                # A failed reattachment leaves the population unusable. Let
                # the next request prepare a fresh scene instead of retrying it.
                self.clear_scene()
                raise
            camera_changed = True
            size_changed = False
            update_cam_aperture = True
        else:
            update_cam_aperture = size_changed or is_ortho or (projection != getattr(self, "_last_projection", None))

        cam_params = None
        if self._viewport_camera_dirty or ((
            not scene_changed
            or self.last_update_kind in ("material-delta", "material-delta-fast", "cache-hit", "retained-scene")
        ) and (
            size_changed
            or camera_changed
            or (settled_from_interactive and not unchanged_brush_release)
            or (switched_scene and self.last_update_kind in ("material-delta", "material-delta-fast", "cache-hit", "retained-scene"))
        )):
            cam_params = self._compute_camera_params(request, width, height)
            self._write_live_camera(
                active_cam_path, cam_params,
                update_aperture=update_cam_aperture or self._viewport_camera_dirty,
            )
        self.last_camera_key = camera_key
        self._last_projection = projection
        self.last_width, self.last_height = width, height

        # 2. Update selection outline if requested
        transform_edit = transform_edit_view(self.current_usd_stage, graph, request.get('transformGizmoNodeId'),
                                             request.get('transformEdit'), request.get('frame', 0),
                                             anchor_center=getattr(self, 'camera_anchor', (None,))[0])
        requested_selection = transform_edit['paths'] if transform_edit is not None else request.get("selection", [])
        if not isinstance(requested_selection, list):
            requested_selection = [requested_selection] if requested_selection else []
        requested_selection = [str(p) for p in requested_selection if p]
        if switched_scene or scene_changed:
            self._material_users_cache = None

        if requested_selection != self.last_requested_selection or switched_scene or scene_changed:
            object_outline = []
            material_outline = []
            if requested_selection and self.current_usd_stage:
                from pxr import UsdShade
                inspection_stage = self._material_inspection_stage()
                for sel_path in requested_selection:
                    p = inspection_stage.GetPrimAtPath(Sdf.Path(sel_path))
                    if not p:
                        continue
                    if p.IsA(UsdShade.Material):
                        if self._material_users_cache is None:
                            self._material_users_cache = usd_graph.compute_material_users(inspection_stage)
                        material_outline.extend(sorted(self._material_users_cache.get(str(p.GetPath()), ())))
                    elif p.IsA(UsdGeom.Mesh):
                        object_outline.append(str(p.GetPath()))
                    else:
                        for child in inspection_stage.Traverse(Usd.TraverseInstanceProxies()):
                            if child.GetPath().HasPrefix(p.GetPath()):
                                if child.IsA(UsdGeom.Mesh):
                                    object_outline.append(str(child.GetPath()))
                                elif child.IsA(UsdShade.Material):
                                    if self._material_users_cache is None:
                                        self._material_users_cache = usd_graph.compute_material_users(inspection_stage)
                                    material_outline.extend(sorted(self._material_users_cache.get(str(child.GetPath()), ())))
            object_outline = list(dict.fromkeys(object_outline))
            obj_set = set(object_outline)
            material_outline = [m for m in dict.fromkeys(material_outline) if m not in obj_set]
            to_outline = object_outline + material_outline
            # Remove outline on previous selection meshes
            if self.active_selection:
                try:
                    self.renderer.set_selection_outline_group_strings(self.active_selection, 0)
                except Exception:
                    pass
            # Set outline on new selection meshes (group 1 = object, group 2 = material)
            if object_outline:
                try:
                    self.renderer.set_selection_outline_group_strings(object_outline, 1)
                except Exception:
                    pass
            if material_outline:
                try:
                    self.renderer.set_selection_outline_group_strings(material_outline, 2)
                except Exception:
                    pass
            self.last_requested_selection = requested_selection
            self.active_selection = to_outline

        self._sync_viewport_visibility(
            isolated_prim,
            hidden_prims,
            force=scene_changed and bool(isolated_prim or hidden_prims),
        )
        scene_ms = (time.perf_counter() - t_scene_start) * 1000
        t_step_start = time.perf_counter()
        # 3. Step the Omniverse RTX renderer
        products = {active_product}

        # Enqueue pick query if requested (e.g. Ctrl+click on viewport)
        pick_coord = request.get("pick")
        pick_surface = bool(request.get("pickSurface"))
        if isinstance(pick_coord, (list, tuple)) and len(pick_coord) == 2:
            try:
                u, v = float(pick_coord[0]), float(pick_coord[1])
                # NDC rectangle for pixel query clamped to [0, 1]
                half_w, half_h = 0.5 / max(1, width), 0.5 / max(1, height)
                l = max(0.0, min(0.999, u - half_w))
                t = max(0.0, min(0.999, v - half_h))
                r = max(0.001, min(1.0, u + half_w))
                b = max(0.001, min(1.0, v + half_h))
                if pick_surface:
                    x = max(0, min(width - 1, int(u * width)))
                    y = max(0, min(height - 1, int(v * height)))
                    self.renderer.enqueue_pick_query(
                        active_product, x / width, y / height, (x + 1) / width, (y + 1) / height,
                        flags=ovrtx.OVRTX_PICK_FLAG_INCLUDE_TRACKED_INFO,
                    )
                else:
                    self.renderer.enqueue_pick_query(active_product, l, t, r, b)
            except Exception as e:
                sys.stderr.write(f"Ovrtx enqueue pick query error: {e}\n")

        step_timeout = 180 if (scene_changed or getattr(self, "_first_refinement_pending", False)) else 60
        if scene_changed:
            self._first_refinement_pending = True
        if full_rtx_this_frame:
            phase_name = f"rendering first frame after scene rebuild Ã‚Â· {rebuild_reason}"
            should_report = True
        elif self.last_update_kind == "cache-hit":
            phase_name = "rendering from prepared preview"
            should_report = bool(switched_scene)
        elif scene_changed and self.last_update_kind in ("material-delta", "material-delta-fast"):
            phase_name = "rendering updated materials"
            should_report = True
        elif fast_texture_update:
            phase_name = "rendering updated MaterialX shaders"
            should_report = True
        elif projection_changed:
            phase_name = "rendering NVIDIA frame"
            should_report = False
        elif getattr(self, "_first_refinement_pending", False):
            phase_name = "refining preview"
            should_report = True
        else:
            phase_name = "rendering NVIDIA frame"
            should_report = bool(switched_scene)
        need_pt_spp_raise = (
            render_mode == "pathTracing"
            and (bool(getattr(self, "_pt_spp_at_one", False))
                 or getattr(self, "_pt_applied_target", None) != target_spp)
        )
        facial_draw_result = None
        facial_draw = request.get("facialDraw")
        facial_seq = facial_draw.get("seq") if isinstance(facial_draw, dict) else None
        if (
            isinstance(facial_draw, dict)
            and facial_seq is not None
            and facial_seq != getattr(self, "_last_facial_draw_seq", None)
            and self.stage is not None
            and self.current_usd_stage is not None
            and getattr(self, "last_view_projection", None) is not None
        ):
            self._last_facial_draw_seq = facial_seq
            try:
                _wdir = os.path.dirname(os.path.abspath(__file__))
                if _wdir and _wdir not in sys.path:
                    sys.path.insert(0, _wdir)
                from eyebrow_node import (
                    _extract_world_mesh,
                    _resolve_target_mesh,
                    apply_eyebrow,
                    apply_eyelash,
                    apply_hair_locks,
                    raycast_mesh_points,
                )

                raw_curve = facial_draw.get("curve") or []
                if len(raw_curve) >= 2:
                    # Downsample freehand stroke to 6 clean editable spline control points
                    n_ctrl = min(6, len(raw_curve))
                    idxs = np.linspace(0, len(raw_curve) - 1, n_ctrl).round().astype(np.int32)
                    sampled_2d = [raw_curve[int(i)] for i in idxs]

                    vp = np.asarray(self.last_view_projection, dtype=np.float64).reshape(4, 4)
                    inv_vp = np.linalg.inv(vp)
                    ray_origins = []
                    ray_dirs = []
                    for nx, ny in sampled_2d:
                        ndc_x = float(nx) * 2.0 - 1.0
                        ndc_y = 1.0 - float(ny) * 2.0
                        p_near = np.array([ndc_x, ndc_y, -1.0, 1.0]) @ inv_vp
                        p_far = np.array([ndc_x, ndc_y, 1.0, 1.0]) @ inv_vp
                        p_near = p_near[:3] / max(abs(p_near[3]), 1e-9)
                        p_far = p_far[:3] / max(abs(p_far[3]), 1e-9)
                        ray_origins.append(p_near)
                        ray_dirs.append(p_far - p_near)

                    # Pick target head mesh
                    mode = str(facial_draw.get("mode") or "eyebrow")
                    target_prim_hint = str(facial_draw.get("targetPrim") or "")
                    mesh_prim = _resolve_target_mesh(self.current_usd_stage, target_prim_hint)
                    if mesh_prim is not None:
                        mesh_data = _extract_world_mesh(mesh_prim, time_code=Usd.TimeCode(self._population_sample))
                        hits = raycast_mesh_points(
                            mesh_data,
                            np.asarray(ray_origins, dtype=np.float64),
                            np.asarray(ray_dirs, dtype=np.float64),
                        ) if mesh_data is not None else []
                        if len(hits) >= 2:
                            ov_stage = Usd.Stage.CreateInMemory()
                            _copy_stage_metrics(ov_stage, self.current_usd_stage)
                            if not hasattr(self, "_facial_live_curve_names") or self._facial_live_curve_names is None:
                                self._facial_live_curve_names = {}
                            if not hasattr(self, "_facial_known_curve_paths") or self._facial_known_curve_paths is None:
                                self._facial_known_curve_paths = {}
                            hair_cfg_in = dict(facial_draw.get("hair") or {})
                            t_prim_str = str(mesh_prim.GetPath())
                            if mode == "eyebrow":
                                brow = {**(hair_cfg_in.get("eyebrow") or {}), "targetPrim": t_prim_str, "points": hits}
                                hair_cfg_in["eyebrow"] = brow
                            elif mode == "eyelash_upper":
                                lash = {**(hair_cfg_in.get("eyelash") or {}), "targetPrim": t_prim_str, "upperPoints": hits}
                                hair_cfg_in["eyelash"] = lash
                            elif mode == "eyelash_lower":
                                lash = {**(hair_cfg_in.get("eyelash") or {}), "targetPrim": t_prim_str, "lowerPoints": hits}
                                hair_cfg_in["eyelash"] = lash
                            elif mode.startswith("hair_lock:"):
                                lid = mode[len("hair_lock:"):]
                                locks = list(hair_cfg_in.get("hairLocks") or [])
                                locks = [{**l, "points": hits, "targetPrim": t_prim_str} if l.get("id") == lid else l for l in locks]
                                hair_cfg_in["hairLocks"] = locks

                            draw_specs = [
                                ("eyebrow", "/Scene/Eyebrow_Groom"),
                                ("eyelash", "/Scene/Eyelash_Groom"),
                                ("hairLocks", "/Scene/HairLocks_Groom"),
                            ]
                            emitted_by_kind = {}
                            if isinstance(hair_cfg_in.get("eyebrow"), dict) and len(hair_cfg_in["eyebrow"].get("points") or []) >= 2:
                                live_b = self._resolve_facial_live_curve_name("eyebrow", "/Scene/Eyebrow_Groom")
                                r_b = apply_eyebrow(ov_stage, hair_cfg_in["eyebrow"], mesh_stage=self.current_usd_stage, curves_name=live_b)
                                if r_b.get("curvesPath"):
                                    name_b = r_b["curvesPath"].rsplit("/", 1)[-1]
                                    self._facial_live_curve_names["eyebrow"] = name_b
                                    emitted_by_kind["eyebrow"] = name_b
                            if isinstance(hair_cfg_in.get("eyelash"), dict) and (len(hair_cfg_in["eyelash"].get("upperPoints") or []) >= 2 or len(hair_cfg_in["eyelash"].get("lowerPoints") or []) >= 2):
                                live_l = self._resolve_facial_live_curve_name("eyelash", "/Scene/Eyelash_Groom")
                                r_l = apply_eyelash(ov_stage, hair_cfg_in["eyelash"], mesh_stage=self.current_usd_stage, curves_name=live_l)
                                if r_l.get("curvesPath"):
                                    name_l = r_l["curvesPath"].rsplit("/", 1)[-1]
                                    self._facial_live_curve_names["eyelash"] = name_l
                                    emitted_by_kind["eyelash"] = name_l
                            if isinstance(hair_cfg_in.get("hairLocks"), list) and hair_cfg_in["hairLocks"]:
                                live_k = None if mode.startswith("hair_lock:") else self._resolve_facial_live_curve_name("hairLocks", "/Scene/HairLocks_Groom")
                                r_k = apply_hair_locks(ov_stage, hair_cfg_in["hairLocks"], mesh_stage=self.current_usd_stage, curves_name=live_k, time_code=Usd.TimeCode(self._population_sample))
                                if r_k.get("curvesPath"):
                                    name_k = r_k["curvesPath"].rsplit("/", 1)[-1]
                                    self._facial_live_curve_names["hairLocks"] = name_k
                                    emitted_by_kind["hairLocks"] = name_k

                            for kind, scope_path in draw_specs:
                                emitted_name = emitted_by_kind.get(kind)
                                if not emitted_name:
                                    continue
                                known_paths = self._facial_known_curve_paths.setdefault(kind, set())
                                base_scope = self.current_usd_stage.GetPrimAtPath(scope_path)
                                if base_scope and base_scope.IsValid():
                                    for ch in base_scope.GetChildren():
                                        if ch.IsA(UsdGeom.BasisCurves):
                                            known_paths.add(str(ch.GetPath()))
                                keep_cpath = f"{scope_path}/{emitted_name}"
                                for old_cpath in list(known_paths):
                                    if old_cpath != keep_cpath:
                                        ov_stage.OverridePrim(old_cpath).SetActive(False)
                                known_paths.add(keep_cpath)

                            scratch_dir = os.path.join(tempfile.gettempdir(), "sublayer_ovrtx_facial")
                            os.makedirs(scratch_dir, exist_ok=True)
                            seq = getattr(self, "_facial_groom_overlay_seq", 0) + 1
                            self._facial_groom_overlay_seq = seq
                            new_path = os.path.join(scratch_dir, f"orchflow_ovrtx_facial_{seq}_{uuid.uuid4().hex[:8]}.usdc")
                            ov_stage.GetRootLayer().Export(new_path)
                            for old_kind, old_h in list(getattr(self, "_facial_groom_handles", {}).items()):
                                if old_h is not None:
                                    ovstage.population.remove_usd(self.stage, old_h)
                                old_p = (getattr(self, "_facial_groom_paths", {}) or {}).get(old_kind)
                                if old_p and old_p != new_path and os.path.isfile(old_p):
                                    try:
                                        os.remove(old_p)
                                    except OSError:
                                        pass
                            self._facial_groom_handles = {}
                            self._facial_groom_paths = {}
                            prev_handle = getattr(self, "_facial_groom_overlay_handle", None)
                            prev_path = getattr(self, "_facial_groom_overlay_path", None)
                            if prev_handle is not None:
                                ovstage.population.remove_usd(self.stage, prev_handle)
                                self._facial_groom_overlay_handle = None
                            self._facial_groom_overlay_handle = ovstage.population.add_usd_reference(self.stage, new_path, "/")
                            self._facial_groom_overlay_path = new_path
                            self.ordinal += 1
                            ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
                            self._write_viewport_resolution()
                            self.stage.compute_hierarchy(
                                self.ordinal,
                                self.ordinal,
                                model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
                            )
                            self.stage.advance_write_floor(self.ordinal).wait()
                            if prev_path and prev_path != new_path:
                                try:
                                    os.remove(prev_path)
                                except OSError:
                                    pass
                            camera_changed = True
                            self._pt_spp_at_one = (render_mode == "pathTracing" and target_spp > 1)
                            self._pt_stall_count = 0
                            facial_draw_result = {
                                "mode": mode,
                                "nodeId": facial_draw.get("nodeId"),
                                "targetPrim": t_prim_str,
                                "points": hits,
                            }
            except Exception as exc:
                sys.stderr.write(f"[ovrtx] facialDraw failed: {exc}\n")

        hair_brush = request.get("hairBrush")
        upload_context = (self.stage, self.current_usd_stage, self.ordinal)
        if self.last_brush_upload is not None and self.last_brush_upload[0] != upload_context:
            self.last_brush_upload = None
            self.last_brush_frame = None
        previous_brush_frame = self.last_brush_frame
        hair_brushed = False
        hair_topology_changed = False
        reused_all_brush_points = False
        committed_groom_deltas = None
        committed_groom_handle = None
        committed_groom_node_id = None
        hair_sim_ms = None
        hair_upload_ms = None
        groom_encode_ms = None
        hair_stats = None
        hair_pinned_count = None
        active_graph = graph if isinstance(graph, dict) else getattr(self, "last_graph", None)
        hair_cfg = None
        tid = None
        if isinstance(active_graph, dict):
            tid = (
                (hair_brush.get("nodeId") if isinstance(hair_brush, dict) else None)
                or request.get("activeHairNodeId")
                or active_graph.get("targetNodeId")
            )
            for n in active_graph.get("nodes") or []:
                if n.get("id") == tid and n.get("operation") == "hair":
                    hair_cfg = n.get("hair")
                    break
        brush_seq = hair_brush.get("seq") if isinstance(hair_brush, dict) else None
        is_new_brush_seq = (brush_seq is None) or (brush_seq != getattr(self, "last_hair_brush_seq", None))
        if (
            isinstance(hair_brush, dict)
            and is_new_brush_seq
            and self.stage is not None
            and self.current_usd_stage is not None
            and hasattr(self, "last_camera_basis")
        ):
            self.last_hair_brush_seq = brush_seq
            if isinstance(hair_cfg, dict) and hair_cfg.get("simEnabled"):
                _wdir = os.path.dirname(os.path.abspath(__file__))
                if _wdir not in sys.path:
                    sys.path.insert(0, _wdir)
                import hair_sim
                commit_usd = bool(hair_brush.get("commitUsd", False))
                uploaded_points = self.last_brush_upload[1] if self.last_brush_upload else None
                self.last_brush_upload = None
                self.last_brush_frame = None
                unchanged_uploads = set()
                hair_stats = {"totalStrands": 0, "guideStrands": 0, "fullSolveStrands": 0}
                hair_sim_started = time.perf_counter()
                with Usd.EditContext(self.current_usd_stage, self.current_usd_stage.GetSessionLayer()):
                    updates = hair_sim.step_hair_brush(
                        self.current_usd_stage,
                        hair_cfg,
                        usd_graph._hair_query_matches,
                        hair_brush,
                        self.last_camera_basis,
                        write_usd=commit_usd,
                        return_gpu=(not commit_usd),
                        diagnostics=hair_stats,
                        uploaded_points=uploaded_points,
                        unchanged_uploads=unchanged_uploads,
                        frame=float(request.get("frame", 0)),
                    )
                hair_sim_ms = (time.perf_counter() - hair_sim_started) * 1000
                hair_topology_changed = hair_sim.pop_topology_changed(
                    self.current_usd_stage,
                    hair_cfg,
                    usd_graph._hair_query_matches,
                )
                fx_updates = []
                if updates and usd_graph.has_guided_strands(active_graph):
                    from hair_post_effect import refresh_guided_children
                    from pxr import Vt as _FxVt
                    with Usd.EditContext(self.current_usd_stage, self.current_usd_stage.GetSessionLayer()):
                        for guide_path, points in updates:
                            guide = self.current_usd_stage.GetPrimAtPath(guide_path)
                            if guide and guide.GetChildren():
                                local = points.numpy() if hasattr(points, "numpy") else points
                                fx_updates.extend(refresh_guided_children(
                                    self.current_usd_stage, guide, Usd.TimeCode.Default(),
                                    _FxVt.Vec3fArray.FromNumpy(np.asarray(local, dtype=np.float32))))
                if updates or hair_topology_changed:
                    self.pending_groom_graph = None
                    self.pending_groom_frame = None
                    self.live_groom_modified = True
                if hair_topology_changed:
                    from pxr import Gf as _Gf_t, Sdf as _Sdf_t, UsdShade as _UsdShade_t, Vt as _Vt_t
                    import numpy as _np_ext
                    upload_started = time.perf_counter()
                    base_stage = Usd.Stage.Open(self.base_layer) if self.base_layer is not None else None
                    ov_stage = Usd.Stage.CreateInMemory()
                    _copy_stage_metrics(ov_stage, self.current_usd_stage)
                    updated_set = {p for p, _ in (updates or []) + fx_updates}
                    mat_defined = False
                    for src_prim in self.current_usd_stage.Traverse():
                        if src_prim.IsInstanceProxy() or not src_prim.IsA(UsdGeom.BasisCurves):
                            continue
                        p_str_t = str(src_prim.GetPath())
                        if updated_set and p_str_t not in updated_set:
                            continue
                        sc = UsdGeom.BasisCurves(src_prim)
                        c_val = sc.GetCurveVertexCountsAttr().Get()
                        p_val = sc.GetPointsAttr().Get()
                        w_val = sc.GetWidthsAttr().Get()
                        ext_val = None
                        if p_val is not None:
                            try:
                                _pa = _np_ext.asarray(p_val, dtype=_np_ext.float32)
                                if len(_pa) > 0:
                                    ext_val = _Vt_t.Vec3fArray([
                                        _Gf_t.Vec3f(*_pa.min(axis=0).tolist()),
                                        _Gf_t.Vec3f(*_pa.max(axis=0).tolist()),
                                    ])
                            except Exception:
                                pass
                        is_new_created = (
                            p_str_t == "/Scene/CreatedHair"
                            or p_str_t.endswith("/CreatedHair")
                            or (base_stage is not None and not base_stage.GetPrimAtPath(src_prim.GetPath()).IsValid())
                        )
                        # Sync into base_layer in memory (for future resize/pool rebuilds)
                        if base_stage is not None:
                            dst_prim = base_stage.GetPrimAtPath(src_prim.GetPath())
                            if not dst_prim or not dst_prim.IsValid():
                                dst_prim = UsdGeom.BasisCurves.Define(base_stage, src_prim.GetPath()).GetPrim()
                                UsdGeom.Xformable(dst_prim).SetResetXformStack(True)
                                _dst_bc = UsdGeom.BasisCurves(dst_prim)
                                _dst_bc.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
                                _dst_bc.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
                                _dst_bc.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
                                _dst_bc.SetWidthsInterpolation(sc.GetWidthsInterpolation() or UsdGeom.Tokens.vertex)
                                dc_primvar = UsdGeom.PrimvarsAPI(dst_prim).CreatePrimvar(
                                    "displayColor", _Sdf_t.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant
                                )
                                dc_primvar.Set(_Vt_t.Vec3fArray([_Gf_t.Vec3f(0.14, 0.08, 0.05)]))
                                _mat_b = _UsdShade_t.Material.Define(base_stage, "/Scene/_OrchFlowCreatedHairMat")
                                _sh_b = _UsdShade_t.Shader.Define(base_stage, "/Scene/_OrchFlowCreatedHairMat/Surface")
                                _sh_b.CreateIdAttr("UsdPreviewSurface")
                                _sh_b.CreateInput("diffuseColor", _Sdf_t.ValueTypeNames.Color3f).Set(_Gf_t.Vec3f(0.14, 0.08, 0.05))
                                _sh_b.CreateInput("roughness", _Sdf_t.ValueTypeNames.Float).Set(0.42)
                                _mat_b.CreateSurfaceOutput().ConnectToSource(_sh_b.ConnectableAPI(), "surface")
                                _UsdShade_t.MaterialBindingAPI.Apply(dst_prim).Bind(_mat_b)
                            dc = UsdGeom.BasisCurves(dst_prim)
                            if c_val is not None:
                                dc.CreateCurveVertexCountsAttr().Set(c_val)
                            if p_val is not None:
                                dc.CreatePointsAttr().Set(p_val)
                            if ext_val is not None:
                                dc.CreateExtentAttr().Set(ext_val)
                            if w_val is not None:
                                dc.CreateWidthsAttr().Set(w_val)
                        # Author ONLY the changed BasisCurves into a tiny overlay USD reference
                        if is_new_created:
                            ov_prim = UsdGeom.BasisCurves.Define(ov_stage, src_prim.GetPath()).GetPrim()
                            UsdGeom.Xformable(ov_prim).SetResetXformStack(True)
                            _ov_bc = UsdGeom.BasisCurves(ov_prim)
                            _ov_bc.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
                            _ov_bc.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
                            _ov_bc.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
                            _ov_bc.SetWidthsInterpolation(sc.GetWidthsInterpolation() or UsdGeom.Tokens.vertex)
                            ov_dc = UsdGeom.PrimvarsAPI(ov_prim).CreatePrimvar(
                                "displayColor", _Sdf_t.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant
                            )
                            ov_dc.Set(_Vt_t.Vec3fArray([_Gf_t.Vec3f(0.14, 0.08, 0.05)]))
                            if not mat_defined:
                                _mat_o = _UsdShade_t.Material.Define(ov_stage, "/Scene/_OrchFlowCreatedHairMat")
                                _sh_o = _UsdShade_t.Shader.Define(ov_stage, "/Scene/_OrchFlowCreatedHairMat/Surface")
                                _sh_o.CreateIdAttr("UsdPreviewSurface")
                                _sh_o.CreateInput("diffuseColor", _Sdf_t.ValueTypeNames.Color3f).Set(_Gf_t.Vec3f(0.14, 0.08, 0.05))
                                _sh_o.CreateInput("roughness", _Sdf_t.ValueTypeNames.Float).Set(0.42)
                                _mat_o.CreateSurfaceOutput().ConnectToSource(_sh_o.ConnectableAPI(), "surface")
                                mat_defined = True
                            _UsdShade_t.MaterialBindingAPI.Apply(ov_prim).Bind(
                                _UsdShade_t.Material(ov_stage.GetPrimAtPath("/Scene/_OrchFlowCreatedHairMat"))
                            )
                        else:
                            ov_prim = ov_stage.OverridePrim(src_prim.GetPath())
                            _ov_bc = UsdGeom.BasisCurves(ov_prim)
                        if c_val is not None:
                            _ov_bc.CreateCurveVertexCountsAttr().Set(c_val)
                        if p_val is not None:
                            _ov_bc.CreatePointsAttr().Set(p_val)
                        if ext_val is not None:
                            _ov_bc.CreateExtentAttr().Set(ext_val)
                        if w_val is not None:
                            _ov_bc.CreateWidthsAttr().Set(w_val)
                    scratch_dir = os.path.dirname(self.temp_usd_path) if self.temp_usd_path else (
                        os.environ.get("ORCHFLOW_OVRTX_SCRATCH") or os.path.join(tempfile.gettempdir(), "orchflow_ovrtx_scratch")
                    )
                    os.makedirs(scratch_dir, exist_ok=True)
                    topo_seq = getattr(self, "_hair_topo_overlay_seq", 0) + 1
                    self._hair_topo_overlay_seq = topo_seq
                    new_topo_path = os.path.join(scratch_dir, f"orchflow_ovrtx_hair_topo_{topo_seq}_{uuid.uuid4().hex[:8]}.usdc")
                    ov_stage.GetRootLayer().Export(new_topo_path)
                    prev_topo_handle = getattr(self, "_hair_topo_overlay_handle", None)
                    prev_topo_path = getattr(self, "_hair_topo_overlay_path", None)
                    if prev_topo_handle is not None:
                        ovstage.population.remove_usd(self.stage, prev_topo_handle)
                        self._hair_topo_overlay_handle = None
                    self._hair_topo_overlay_handle = ovstage.population.add_usd_reference(self.stage, new_topo_path, "/")
                    self._hair_topo_overlay_path = new_topo_path
                    self.ordinal += 1
                    ovstage.population.apply_usd_changes(self.stage, ordinal=self.ordinal)
                    self._write_viewport_resolution()
                    self.stage.compute_hierarchy(
                        self.ordinal,
                        self.ordinal,
                        model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
                    )
                    self.stage.advance_write_floor(self.ordinal).wait()
                    self._pt_spp_at_one = (render_mode == "pathTracing" and target_spp > 1)
                    self._pt_max_bounces = 8
                    self._pt_stall_count = 0
                    if prev_topo_path and prev_topo_path != new_topo_path and os.path.isfile(prev_topo_path):
                        try:
                            os.remove(prev_topo_path)
                        except OSError:
                            pass
                    hair_upload_ms = (time.perf_counter() - upload_started) * 1000
                    self.last_update_kind = "hair-brush"
                    hair_brushed = True
                elif updates:
                    render_updates = [(path, points) for path, points in updates if path not in unchanged_uploads] + fx_updates
                    reused_all_brush_points = not render_updates
                    if render_updates:
                        upload_started = time.perf_counter()
                        self._write_hair_points_to_ovstage(render_updates)
                        hair_upload_ms = (time.perf_counter() - upload_started) * 1000
                        self.last_update_kind = "hair-brush"
                        hair_brushed = True
                        if not commit_usd:
                            self.last_brush_upload = (
                                (self.stage, self.current_usd_stage, self.ordinal), dict(render_updates),
                            )
                if commit_usd and (updates or hair_brush.get("undoStroke")):
                    phase("saving hair groom")
                    groom_encode_started = time.perf_counter()
                    committed_groom_deltas = hair_sim.export_session_groom_deltas(
                        self.current_usd_stage,
                        hair_cfg,
                        usd_graph._hair_query_matches,
                        local_updates=updates,
                        acknowledge=True,
                    )
                    groom_encode_ms = (time.perf_counter() - groom_encode_started) * 1000
                    committed_groom_node_id = tid
                    expected_graph = usd_graph.graph_after_groom_commit(active_graph, tid, committed_groom_deltas)
                    if expected_graph is not None and not (hair_topology_changed and usd_graph.has_guided_strands(active_graph)):
                        self.pending_groom_graph = (expected_graph, request.get("cameraSession"), scene_suffix)
                        if expected_graph != active_graph:
                            committed_groom_handle = f"groom-{uuid.uuid4().hex}"
                            committed_graph = usd_graph.graph_after_groom_commit(raw_graph, tid, committed_groom_deltas)
                            self._register_render_graph(committed_groom_handle, committed_graph or expected_graph)
        self._sync_hybrid_clay_overlay(req_mat_mode == "solid", render_mode=render_mode, target_spp=target_spp)
        pin_tool = isinstance(hair_brush, dict) and str(hair_brush.get("tool") or "").lower() in ("pin", "unpin")
        cache_brush = request.get("cacheBrush")
        c_updates = []
        committed_cache_deltas = None
        committed_anatomy_fits = None
        committed_anatomy_node_id = None
        committed_cache_masks = None
        committed_cache_layer_id = None
        committed_cache_node_id = None
        cache_sim_ms = None
        c_brush_seq = cache_brush.get("seq") if isinstance(cache_brush, dict) else None
        is_new_cache_seq = (c_brush_seq is None) or (c_brush_seq != getattr(self, "last_cache_brush_seq", None))
        if (
            isinstance(cache_brush, dict)
            and not is_new_cache_seq
            and self.native_popup
            and self.native_popup.is_open()
            and (cache_brush.get("anatomyPrepare") or cache_brush.get("anatomyGlobal") or cache_brush.get("anatomyRelax"))
        ):
            self.native_popup.set_busy(False)
        if (
            isinstance(cache_brush, dict)
            and is_new_cache_seq
            and self.stage is not None
            and self.current_usd_stage is not None
            and hasattr(self, "last_camera_basis")
            and isinstance(active_graph, dict)
        ):
            self.last_cache_brush_seq = c_brush_seq
            ctid = (
                cache_brush.get("nodeId")
                or request.get("activeCacheEditNodeId")
                or active_graph.get("targetNodeId")
            )
            cache_cfg = None
            for n in active_graph.get("nodes") or []:
                if n.get("id") == ctid and n.get("operation") == "cache_edit":
                    cache_cfg = n.get("cacheEdit")
                    break
            if not isinstance(cache_cfg, dict) and self.native_popup and self.native_popup.is_open():
                if cache_brush.get("anatomyPrepare") or cache_brush.get("anatomyGlobal") or cache_brush.get("anatomyRelax"):
                    self.native_popup.set_busy(False)
            if isinstance(cache_cfg, dict):
                _wdir = os.path.dirname(os.path.abspath(__file__))
                if _wdir not in sys.path:
                    sys.path.insert(0, _wdir)
                import cache_edit as _cache_edit
                c_frame = float(request.get("frame", 0.0))
                commit_c = bool(cache_brush.get("commitUsd", False))
                c_started = time.perf_counter()
                _popup_busy_set = False
                if self.native_popup and self.native_popup.is_open():
                    if cache_brush.get("anatomyPrepare"):
                        self.native_popup.set_busy(True, "Fitting anatomy and preparing solver...")
                        _popup_busy_set = True
                    elif cache_brush.get("anatomyGlobal"):
                        self.native_popup.set_busy(True, "Applying anatomy edit...")
                        _popup_busy_set = True
                if cache_brush.get("anatomyPrepare"):
                    phase("fitting anatomy and preparing solver", timeout=180)
                elif cache_brush.get("anatomyGlobal"):
                    phase("applying anatomy edit", timeout=180)
                    def anatomy_progress(message):
                        phase(message, timeout=180)
                        if self.native_popup and self.native_popup.is_open():
                            self.native_popup.set_busy(True, message)
                    cache_brush = {**cache_brush, "_anatomyProgress": anatomy_progress}
                elif cache_brush.get("anatomyRelax"):
                    phase("relaxing anatomical tissue", timeout=180)
                try:
                    with Usd.EditContext(self.current_usd_stage, self.current_usd_stage.GetSessionLayer()):
                        c_updates = _cache_edit.step_cache_brush(
                            self.current_usd_stage,
                            cache_cfg,
                            cache_brush,
                            self.last_camera_basis,
                            frame=c_frame,
                            write_usd=commit_c,
                            return_gpu=(not commit_c),
                        )
                finally:
                    if self.native_popup and self.native_popup.is_open() and (
                        _popup_busy_set
                        or cache_brush.get("anatomyPrepare")
                        or cache_brush.get("anatomyGlobal")
                        or cache_brush.get("anatomyRelax")
                        or commit_c
                    ):
                        self.native_popup.set_busy(False)
                if cache_brush.get("anatomyPrepare"):
                    phase("saving fitted anatomy", timeout=180)
                    committed_anatomy_fits = _cache_edit.export_anatomy_fits(self.current_usd_stage, cache_cfg, c_frame)
                    committed_anatomy_node_id = ctid
                cache_sim_ms = (time.perf_counter() - c_started) * 1000
                if c_updates:
                    self._write_hair_points_to_ovstage(c_updates)
                    self._invalidate_stage_pool_entries()
                    self.last_update_kind = "cache-brush"
                    hair_brushed = True
                elif (
                    cache_brush.get("clearMask")
                    or cache_brush.get("invertMask")
                    or str(cache_brush.get("tool", "")).lower() in ("mask", "unmask")
                ):
                    self.last_update_kind = "cache-mask"
                    hair_brushed = True
                elif cache_brush.get("dotAction") or str(cache_brush.get("tool", "")) == "dots":
                    self.last_update_kind = "cache-dots"
                    hair_brushed = True
                if commit_c and (
                    c_updates
                    or cache_brush.get("anatomyRelax")
                    or cache_brush.get("undoStroke")
                    or cache_brush.get("clearMask")
                    or cache_brush.get("invertMask")
                    or str(cache_brush.get("tool", "")).endswith("mask")
                ):
                    committed_cache_layer_id, committed_cache_deltas, committed_cache_masks = (
                        _cache_edit.export_session_cache_deltas(self.current_usd_stage, cache_cfg, frame=c_frame)
                    )
                    committed_cache_node_id = ctid
                    self.pending_cache_commit = (
                        ctid,
                        committed_cache_deltas,
                        committed_cache_masks,
                        scene_suffix,
                    )
        fur_brush = request.get("furMaskBrush")
        if (
            isinstance(fur_brush, dict)
            and self.stage is not None
            and self.current_usd_stage is not None
            and hasattr(self, "last_camera_basis")
            and isinstance(active_graph, dict)
        ):
            fnid = str(fur_brush.get("nodeId") or active_graph.get("targetNodeId") or "")
            fur_cfg_live = None
            for n in active_graph.get("nodes") or []:
                if n.get("id") == fnid and n.get("operation") == "fur":
                    fur_cfg_live = n.get("fur")
                    break
            if isinstance(fur_cfg_live, dict):
                _wdir = os.path.dirname(os.path.abspath(__file__))
                if _wdir not in sys.path:
                    sys.path.insert(0, _wdir)
                import fur_node as _fur_node
                dep_paths_fur = {
                    d["id"]: d["path"]
                    for d in (active_graph.get("dependencies") or [])
                    if d.get("id") and d.get("path")
                }
                fur_res = _fur_node.step_fur_mask_brush(
                    self.current_usd_stage,
                    fur_cfg_live,
                    dep_paths_fur,
                    fnid,
                    fur_brush,
                    self.last_camera_basis,
                    frame=float(request.get("frame", 0.0)),
                )
                if fur_res.get("changed"):
                    with Usd.EditContext(self.current_usd_stage, self.current_usd_stage.GetSessionLayer()):
                        _fur_node.apply_fur(
                            self.current_usd_stage,
                            fur_cfg_live,
                            dep_paths=dep_paths_fur,
                            node_id=fnid,
                            painting_active=True,
                        )
                    self.last_graph_hash = None
                    self._flush_stage_pool()
                    hair_brushed = True
        cache_mask_tool = isinstance(cache_brush, dict) and str(cache_brush.get("tool") or "").lower() in ("mask", "unmask")
        show_cache_mask = bool(request.get("showCacheMask")) or cache_mask_tool
        self._cache_mask_overlay_active = show_cache_mask
        show_hair_pins = bool(request.get("showHairPins")) or pin_tool
        pin_data_changed = pin_tool or hair_topology_changed or (
            isinstance(hair_brush, dict) and bool(hair_brush.get("clearPins") or hair_brush.get("undoStroke"))
        )
        pin_overlay_changed = show_hair_pins != self._pin_mat_overlay_active
        if (
            isinstance(hair_cfg, dict)
            and hair_cfg.get("simEnabled")
            and self.stage is not None
            and self.current_usd_stage is not None
            and (pin_data_changed or pin_overlay_changed or (show_hair_pins and scene_changed))
        ):
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            import hair_sim
            hair_pinned_count, color_updates = hair_sim.get_pinned_strand_vertex_colors(
                self.current_usd_stage,
                hair_cfg,
                usd_graph._hair_query_matches,
                include_colors=show_hair_pins,
            )
            if self._update_hair_pin_overlay(show_hair_pins, color_updates):
                # Only changing the USD overlay can restore USD-authored points.
                # Updating display colors on the live stage leaves points intact.
                if pin_overlay_changed:
                    pts_updates = hair_sim.get_active_hair_points(
                        self.current_usd_stage,
                        hair_cfg,
                        usd_graph._hair_query_matches,
                    )
                    if pts_updates:
                        self._write_hair_points_to_ovstage(pts_updates)
                hair_brushed = True
        elif self._pin_mat_overlay_active and self.stage is not None and (
            not isinstance(hair_cfg, dict) or not hair_cfg.get("simEnabled") or self.current_usd_stage is None
        ):
            if self._update_hair_pin_overlay(False, []):
                if isinstance(hair_cfg, dict) and self.current_usd_stage is not None:
                    _wdir = os.path.dirname(os.path.abspath(__file__))
                    if _wdir not in sys.path:
                        sys.path.insert(0, _wdir)
                    import hair_sim
                    pts_updates = hair_sim.get_active_hair_points(
                        self.current_usd_stage,
                        hair_cfg,
                        usd_graph._hair_query_matches,
                    )
                    if pts_updates:
                        self._write_hair_points_to_ovstage(pts_updates)
                hair_brushed = True

        if self._sync_anatomy_mesh_preview(request, active_graph):
            if isinstance(cache_brush, dict) and c_updates:
                self._write_hair_points_to_ovstage(c_updates)
            hair_brushed = True

        if self._viewport_camera_dirty:
            # Pin display can replay the snapshot after the normal camera update.
            if cam_params is None:
                cam_params = self._compute_camera_params(request, width, height)
            self._write_live_camera(active_cam_path, cam_params, update_aperture=True)

        if (
            reused_all_brush_points and committed_groom_deltas is not None
            and not (switched_scene or scene_changed or camera_changed or size_changed or hair_brushed
                     or need_pt_spp_raise or request.get("pick") or self._pending_camera_sync)
            and previous_brush_frame is not None
            and previous_brush_frame[0] == usd_graph.groom_frame_view(request)
            and not (previous_brush_frame[1].get("encoding") == "popup" and not request.get("popupSkipImage"))
        ):
            self._last_interactive = interactive
            total_ms = (time.perf_counter() - t_scene_start) * 1000
            frame = {
                **previous_brush_frame[1], "updateKind": "groom-commit", "interactive": interactive,
                "hairSimMs": hair_sim_ms, "hairSolveStats": hair_stats, "groomEncodeMs": groom_encode_ms,
                "hairUploadMs": hair_upload_ms,
                "sceneMs": scene_ms, "renderMs": 0.0, "captureMs": 0.0, "stepMs": 0.0,
                "totalMs": round(total_ms, 2), "timingMs": round(total_ms, 2), "steps": 0,
            }
            if self.pending_groom_graph is not None:
                self.pending_groom_frame = (previous_brush_frame[0], frame)
            return reuse_presented_image({
                **frame, "hairGroomDeltas": committed_groom_deltas, "hairGroomNodeId": committed_groom_node_id,
                "hairGroomGraphHandle": committed_groom_handle,
            }, request)

        if facial_draw_result is not None:
            response["facialDrawResult"] = facial_draw_result
        first_frame = switched_scene or scene_changed or camera_changed or size_changed or hair_brushed
        # Keep at least 2 bounces during interaction: maxBounces=1 in ovrtx PathTracing drops direct lighting.
        desired_bounces = 2 if (interactive or hair_brushed) else 4
        if render_mode == "pathTracing" and self.stage is not None and getattr(self, "_pt_max_bounces", 4) != desired_bounces:
            self.ordinal += 1
            with ovstage.PathDictionary(self.stage) as paths:
                for prod_path in _VIEWPORT_PRODUCTS:
                    prod_plist = paths.create_path_list_from_strings([prod_path])
                    try:
                        prod_query = self.stage.query_from_path_list(prod_plist)
                        self.stage.write_attribute(
                            prod_query,
                            "omni:rtx:pt:limits:maxBounces",
                            self.ordinal,
                            np.asarray([desired_bounces], dtype=np.uint32),
                            is_array=False,
                            semantic=0,
                        ).wait()
                    finally:
                        paths.destroy_path_list(prod_plist)
            self.stage.compute_hierarchy(
                self.ordinal,
                self.ordinal,
                model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
            )
            self.stage.advance_write_floor(self.ordinal).wait()
            self._pt_max_bounces = desired_bounces
        pick_mesh_only = bool(request.get("pickMeshOnly"))
        pick_target_prim = str(request.get("pickTargetPrim") or "").strip() or None
        step_count = 1 if (interactive or need_pt_spp_raise or hair_brushed or groom_committed or (pick_mesh_only and not scene_changed) or (projection_changed and not scene_changed)) else (
            8 if (switched_scene and not fast_texture_update and self.last_update_kind in ("material-delta", "material-delta-fast"))
            else (4 if (switched_scene and self.last_update_kind == "cache-hit")
                  else (2 if (first_frame or fast_texture_update or request.get("hairEditing")) else (4 if render_mode == "pathTracing" else 2)))
        )
        req_samples = request.get("samples")
        if req_samples is not None and not interactive and not pick_mesh_only:
            step_count = max(1, min(512, int(req_samples)))
        result = None
        picked_prim = None
        picked_material = None
        picked_point = None
        picked_mirror_frame = None
        picked_distance = None
        picked_orbit = None
        pick_pending = bool(pick_coord)
        render_started = time.perf_counter()
        phase(phase_name, timeout=step_timeout, report=should_report or committed_groom_deltas is not None)
        for step_idx in range(step_count):
            if step_idx > 0:
                phase(phase_name, timeout=step_timeout, report=False)
            result = self.renderer.step(render_products=products, delta_time=1 / 60, ordinal=self.ordinal)
            if pick_pending:
                # Pick hits are attached only to the step immediately after the
                # query was enqueued; read them before further steps replace it.
                prim_path, surface_point = self._read_pick_hit(result[active_product].frames[0], pick_surface)
                picked_prim = fog.source_pick(self.current_usd_stage, prim_path)
                skip_volume = bool(request.get("pickSkipVolumes")) and (
                    is_volume_pick(self.current_usd_stage, prim_path) or is_volume_pick(self.current_usd_stage, picked_prim)
                )
                if skip_volume:
                    picked_prim = None
                hit_mesh_path = None
                hit_face_index = None
                if pick_surface and not skip_volume:
                    picked_point = surface_point if prim_path == picked_prim else None
                elif (picked_prim or pick_mesh_only or skip_volume) and self.current_usd_stage and hasattr(self, "last_camera_basis") and isinstance(pick_coord, (list, tuple)) and len(pick_coord) == 2:
                    cb = self.last_camera_basis
                    u_p = float(pick_coord[0])
                    v_p = float(pick_coord[1])
                    fwd = cb["forward"]
                    rgt = cb["right"]
                    upv = cb["up"]
                    if cb.get("orthographic"):
                        ortho_hh = float(cb.get("ortho_half_height", 1.0))
                        ox = (u_p * 2.0 - 1.0) * ortho_hh * float(cb["aspect"])
                        oy = (1.0 - v_p * 2.0) * ortho_hh
                        orig = cb["origin"]
                        rorig = (orig[0] + rgt[0] * ox + upv[0] * oy, orig[1] + rgt[1] * ox + upv[1] * oy, orig[2] + rgt[2] * ox + upv[2] * oy)
                        rdir = fwd
                    else:
                        sx = (u_p * 2.0 - 1.0) * float(cb["tan_half_fov"]) * float(cb["aspect"])
                        sy = (1.0 - v_p * 2.0) * float(cb["tan_half_fov"])
                        rorig = cb["origin"]
                        rdir = (fwd[0] + rgt[0] * sx + upv[0] * sy, fwd[1] + rgt[1] * sx + upv[1] * sy, fwd[2] + rgt[2] * sx + upv[2] * sy)
                    hit = None
                    if skip_volume:
                        hit = raycast_through_volume(self.current_usd_stage, rorig, rdir, Usd.TimeCode(float(request.get("frame", 0))))
                        picked_prim = hit["prim"] if hit else None
                    elif picked_prim and (not pick_mesh_only or not is_excluded_mesh_pick(self.current_usd_stage, picked_prim)):
                        hit = raycast_prim_hit(
                            self.current_usd_stage,
                            picked_prim,
                            rorig,
                            rdir,
                            float(request.get("frame", 0)),
                        )
                    if hit is None and pick_mesh_only:
                        hit = raycast_stage_mesh_hit(
                            self.current_usd_stage,
                            rorig,
                            rdir,
                            float(request.get("frame", 0)),
                            preferred_prim=pick_target_prim,
                        )
                        picked_prim = hit["meshPath"] if hit else None
                    if hit:
                        picked_point = hit["point"]
                        picked_mirror_frame = hit.get("mirrorFrame")
                        hit_mesh_path = hit.get("meshPath")
                        hit_face_index = hit.get("faceIndex")
                        orig = cb["origin"]
                        dx = float(picked_point[0]) - float(orig[0])
                        dy = float(picked_point[1]) - float(orig[1])
                        dz = float(picked_point[2]) - float(orig[2])
                        plane_dist = dx * float(fwd[0]) + dy * float(fwd[1]) + dz * float(fwd[2])
                        euclid_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        picked_distance = float(plane_dist if plane_dist > 1e-4 else euclid_dist)
                    elif picked_prim:
                        prim_obj = self.current_usd_stage.GetPrimAtPath(picked_prim)
                        if prim_obj and prim_obj.IsValid():
                            bbox = UsdGeom.BBoxCache(Usd.TimeCode(float(request.get("frame", 0))), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(prim_obj).ComputeAlignedBox()
                            if not bbox.IsEmpty():
                                mid = bbox.GetMidpoint()
                                orig = cb["origin"]
                                dx, dy, dz = float(mid[0]) - float(orig[0]), float(mid[1]) - float(orig[1]), float(mid[2]) - float(orig[2])
                                plane_dist = dx * float(fwd[0]) + dy * float(fwd[1]) + dz * float(fwd[2])
                                euclid_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                                picked_distance = float(plane_dist if plane_dist > 1e-4 else euclid_dist)
                    if request.get('pickOrbit') and picked_prim:
                        if is_volume_pick(self.current_usd_stage, prim_path) or is_volume_pick(self.current_usd_stage, picked_prim):
                            picked_orbit = raycast_through_volume(
                                self.current_usd_stage, rorig, rdir, Usd.TimeCode(float(request.get("frame", 0))),
                            )
                        else:
                            picked_orbit = {'prim': picked_prim, 'point': picked_point}
                if picked_prim and self.current_usd_stage and not pick_surface:
                    picked_material = usd_graph.resolve_prim_material(
                        self._material_inspection_stage(),
                        picked_prim,
                        hit_mesh_path=hit_mesh_path,
                        face_index=hit_face_index,
                    )
                pick_pending = False
            if render_mode == "pathTracing" and bool(result[active_product].frames[0].converged):
                break
            if not (switched_scene and self.last_update_kind in ("material-delta", "material-delta-fast")) and (time.perf_counter() - t_step_start) >= 1.5:
                break

        render_ms = (time.perf_counter() - render_started) * 1000
        if not scene_changed and getattr(self, "_first_refinement_pending", False):
            self._first_refinement_pending = False
        if need_pt_spp_raise:
            self._write_pt_samples_per_pixel(target_spp)

        step_ms = (time.perf_counter() - t_step_start) * 1000
        t_capture_start = time.perf_counter()
        # 4. Extract pixel tensor and read back to CPU
        frame = result[active_product].frames[0]

        render_var = frame.render_vars["/Render/RenderVar_LdrColor"]
        current_samples = int(frame.progression)
        # In standalone ovrtx PathTracing, frame.progression is the completed sample count (offset by +1)
        # and frame.converged is True once target_spp is reached.
        # In RealTimePathTracing, progression is temporal history frames (starts at 50) and reaches target_spp (or 16).
        if render_mode == "pathTracing":
            display_samples = min(target_spp, max(1, current_samples - 1 if current_samples > 1 else current_samples))
            converged = (not need_pt_spp_raise) and (bool(frame.converged) or display_samples >= target_spp)
            if (
                target_spp > 1
                and not interactive
                and not first_frame
                and not need_pt_spp_raise
                and not hair_brushed
                and not groom_committed
                and not converged
                and display_samples <= 1
            ):
                self._pt_stall_count = getattr(self, "_pt_stall_count", 0) + 1
                if self._pt_stall_count == 2:
                    sys.stderr.write(
                        f"OVRTX PT progression stalled at {display_samples}/{target_spp} "
                        f"(raw={current_samples}, converged={bool(frame.converged)}, ordinal={self.ordinal}, "
                        f"steps={step_count}, updateKind={self.last_update_kind}); re-writing samplesPerPixel.\n"
                    )
                    try:
                        self._write_pt_samples_per_pixel(target_spp)
                    except Exception as err:
                        sys.stderr.write(f"OVRTX samplesPerPixel nudge failed: {err}\n")
                elif self._pt_stall_count >= 4:
                    stall_key = (self.last_graph_hash, self.overlay_path)
                    if getattr(self, "_pt_stall_rebuilt_for", None) != stall_key:
                        sys.stderr.write(
                            f"OVRTX PT progression still stalled at {display_samples}/{target_spp} after {self._pt_stall_count} "
                            f"refinement ticks (raw={current_samples}, ordinal={self.ordinal}, updateKind={self.last_update_kind}); "
                            "rebuilding ovstage in place.\n"
                        )
                        self._pt_stall_rebuilt_for = stall_key
                        self._recover_stalled_ovstage(request, render_mode, target_spp)
            else:
                self._pt_stall_count = 0
                if display_samples > 1 or converged:
                    self._pt_stall_rebuilt_for = None
        else:
            self._pt_stall_count = 0
            rt_samples = max(1, current_samples - 49) if current_samples >= 50 else max(1, current_samples)
            display_samples = min(target_spp, rt_samples)
            converged = bool(frame.converged) or rt_samples >= target_spp

        phase("reading NVIDIA pixels", timeout=20, report=False)
        use_native_popup = bool(request.get("nativePopup"))
        close_native_popup = bool(request.get("closeNativePopup")) or (request.get("nativePopup") is False)
        popup_skip_image = bool(request.get("popupSkipImage"))
        native_popup_open = False
        presented_popup = False
        if close_native_popup and not use_native_popup and self.native_popup is not None:
            try:
                self.native_popup.close()
            except Exception:
                pass
            self.native_popup = None
            self._native_popup_active = False
            self._popup_clean_key = None

        pixels = None
        _wdir = os.path.dirname(os.path.abspath(__file__))
        if _wdir not in sys.path:
            sys.path.insert(0, _wdir)
        # Project Surface Dots once per frame (fast GPU-occluded < 2 ms) so both
        # the native CUDA popup overlay and the main canvas share the exact dot list!
        projected_surface_dots = []
        if self.current_usd_stage is not None and hasattr(self, "last_camera_basis"):
            try:
                import cache_edit as _cache_edit_dots
                projected_surface_dots = _cache_edit_dots.project_session_dots(
                    self.current_usd_stage, self.last_camera_basis, frame=float(request.get("frame", 0))
                ) or []
            except Exception:
                projected_surface_dots = []
        self._last_surface_dots = projected_surface_dots

        if use_native_popup:
            try:
                from hair_kernels import draw_brush_circle_cuda, draw_polyline_cuda, render_var_to_cuda_u8
                from native_cuda_viewport import NativeCudaViewport
                parent_hwnd = int(request.get("popupParentHwnd") or 0)
                prect = request.get("popupRect") if isinstance(request.get("popupRect"), dict) else {}
                rx = int(prect.get("x", 0))
                ry = int(prect.get("y", 0))
                rw = max(64, int(prect.get("width", width)))
                rh = max(64, int(prect.get("height", height)))
                popup_mode = str(request.get("popupMode") or "hair")
                if popup_mode not in ("hair", "cloth"):
                    popup_mode = "hair"
                if self.native_popup is not None and getattr(self.native_popup, "mode", "hair") != popup_mode:
                    try:
                        self.native_popup.close()
                    except Exception:
                        pass
                    self.native_popup = None
                    self._native_popup_active = False
                if self.native_popup is None:
                    popup_title = (
                        "Sublayer RTX Sculpt & Simulation"
                        if popup_mode == "cloth"
                        else "Sublayer Hair Grooming & Live Physics"
                    )
                    self.native_popup = NativeCudaViewport(
                        popup_title, on_input=_emit_popup_input, mode=popup_mode
                    )
                if not self.native_popup.is_open():
                    if not self._native_popup_active:
                        self.native_popup.open(rw, rh, parent_hwnd=parent_hwnd, x=rx, y=ry)
                        self._native_popup_active = True
                    else:
                        # User closed the pop-up window manually
                        self.native_popup = None
                        self._native_popup_active = False
                if self.native_popup is not None and self.native_popup.is_open():
                    popup_status = request.get("popupStatus")
                    if isinstance(popup_status, str) and popup_status:
                        if popup_mode == "cloth":
                            try:
                                import cache_edit as _ce_info
                                _sinfo = _ce_info.get_last_cloth_solver_info()
                                if _sinfo:
                                    popup_status = f"{popup_status} | {_sinfo}"
                            except Exception:
                                pass
                        self.native_popup.set_status(popup_status)
                    if "popupHairFx" in request:
                        self.native_popup.set_hair_fx(request["popupHairFx"])
                    popup_toggles = request.get("popupToggles")
                    if isinstance(popup_toggles, dict):
                        self.native_popup.set_toggles(popup_toggles)
                    popup_tool = request.get("popupTool")
                    if isinstance(popup_tool, str) and popup_tool:
                        self.native_popup.set_active_tool(popup_tool)
                    cuda_res = render_var_to_cuda_u8(render_var, ovrtx, self._cuda_readback_cache)
                    if cuda_res is not None:
                        dev_u8, actual_height, actual_width, stream_ptr = cuda_res
                        import warp as wp
                        # Keep the anatomy in the cached popup background so
                        # cursor-only reblits cannot erase it on mouse movement.
                        if getattr(self, "_popup_clean_u8", None) is None or self._popup_clean_u8.shape != dev_u8.shape:
                            self._popup_clean_u8 = wp.clone(dev_u8)
                        else:
                            wp.copy(self._popup_clean_u8, dev_u8)
                        self._popup_clean_meta = (actual_height, actual_width, stream_ptr)
                        self._popup_clean_key = self._popup_preview_key(request) if cloth_popup else None
                        popup_draw_curve = request.get("popupDrawCurve")
                        if isinstance(popup_draw_curve, list) and len(popup_draw_curve) >= 2:
                            draw_polyline_cuda(dev_u8, actual_height, actual_width, popup_draw_curve)
                        r_px = float(request.get("popupBrushRadiusPx", 0.0) or 0.0)
                        if r_px > 1.0:
                            hnx, hny = self.native_popup.last_hover_norm()
                            draw_brush_circle_cuda(dev_u8, actual_height, actual_width, hnx, hny, r_px)
                        elif cloth_popup and projected_surface_dots and isinstance(popup_tool, str) and popup_tool in ("muscle", "fat", "bone", "cartilage", "skinStretch"):
                            from hair_kernels import draw_surface_dots_cuda
                            hnx, hny = self.native_popup.last_hover_norm()
                            draw_surface_dots_cuda(dev_u8, actual_height, actual_width, projected_surface_dots, hover_nx=hnx, hover_ny=hny)
                        presented_popup = self.native_popup.present_cuda(
                            dev_u8.ptr, actual_width, actual_height, cuda_stream=stream_ptr
                        )
                        native_popup_open = self.native_popup.is_open()
                        if not presented_popup:
                            self._popup_clean_key = None
                        if not native_popup_open:
                            self._native_popup_active = False
            except Exception as popup_err:
                import traceback
                tb = traceback.format_exc()
                sys.stderr.write(f"Native CUDA pop-up present failed: {popup_err}\n{tb}\n")
                try:
                    _log_worker_error("ovrtx_worker", "native_popup", popup_err, tb)
                except Exception:
                    pass
                self._popup_clean_key = None
                presented_popup = False
                native_popup_open = False

        if not (presented_popup and popup_skip_image):
            try:
                from hair_kernels import read_render_var_rgba_cuda
                pixels = read_render_var_rgba_cuda(render_var, ovrtx, self._cuda_readback_cache)
            except Exception:
                pixels = None
            if pixels is None:
                with render_var.map(device=ovrtx.Device.CPU) as rv:
                    arr = np.from_dlpack(rv)
                    if arr.dtype in (np.float32, np.float64):
                        pixels = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                    else:
                        pixels = arr.copy()
                    del arr

        del render_var, frame, result

        capture_ms = (time.perf_counter() - t_capture_start) * 1000
        binary_frame = bool(request.get("binaryFrame"))
        is_fast_frame = interactive or bool(request.get("hairBrush")) or bool(request.get("cacheBrush")) or bool(request.get("hairEditing")) or not converged
        if presented_popup and popup_skip_image:
            encoded_bytes = b""
            encoding = "popup"
            mime = "application/octet-stream"
        else:
            # 5. Compress image to data URI (JPEG for interactive gestures, PNG for idle)
            if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
                raise RuntimeError(f"Unexpected NVIDIA pixel tensor shape: {pixels.shape}")
            actual_height, actual_width = pixels.shape[:2]
            if (actual_width, actual_height) != (width, height):
                raise RuntimeError(f"NVIDIA returned {actual_width}x{actual_height} for requested {width}x{height}; refusing to stretch a stale frame")
            if show_cache_mask:
                pixels = self._composite_cache_mask_overlay(pixels, active_graph, request, actual_width, actual_height)
            phase("encoding viewport image", timeout=15, report=False)
            if binary_frame and is_fast_frame:
                if pixels.shape[2] == 3:
                    rgba = np.empty((actual_height, actual_width, 4), dtype=np.uint8)
                    rgba[:, :, :3] = pixels
                    rgba[:, :, 3] = 255
                elif pixels.flags["C_CONTIGUOUS"] and pixels.dtype == np.uint8:
                    rgba = pixels
                else:
                    rgba = np.ascontiguousarray(pixels, dtype=np.uint8)
                encoded_bytes = memoryview(rgba).cast("B")
                encoding = "rgba"
                mime = "application/octet-stream"
            else:
                img = Image.fromarray(pixels)
                buf = io.BytesIO()
                if interactive:
                    # Drop alpha for JPEG
                    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                        img_rgb = img.convert("RGB")
                    else:
                        img_rgb = img
                    img_rgb.save(buf, format="JPEG", quality=70)
                    encoding = "jpeg"
                    mime = "image/jpeg"
                else:
                    img.save(buf, format="PNG", compress_level=1)
                    encoding = "png"
                    mime = "image/png"
                encoded_bytes = buf.getvalue()
        total_ms = (time.time() - t_total_start) * 1000.0

        vram_used, vram_total = _query_gpu_vram(interactive=is_fast_frame)
        if vram_used and vram_total and (vram_used / vram_total) > 0.70 and len(self.stage_pool) > 1:
            self._flush_stage_pool()
        pose_camera_params = self._compute_camera_params(request, width, height)
        pose_camera = Gf.Camera()
        pose_camera.projection = Gf.Camera.Orthographic if pose_camera_params["is_ortho"] else Gf.Camera.Perspective
        pose_camera.transform = pose_camera_params["matrix"]
        pose_camera.horizontalAperture = pose_camera_params["horizontal_aperture"]
        pose_camera.verticalAperture = pose_camera_params["vertical_aperture"]
        pose_camera.focalLength = pose_camera_params["focal_length"]
        pose_camera.clippingRange = Gf.Range1f(0.001, 1000000.0)
        pose_vp = pose_camera.frustum.ComputeViewMatrix() * pose_camera.frustum.ComputeProjectionMatrix()
        exploded_anchors = []
        exploded_joints = []
        lg_map = getattr(self, "live_grooms", None) or {}
        req_frame = float(request.get("frame", 0))
        skel_paths_seen = set()
        for lg_key, lg_val in lg_map.items():
            if not (isinstance(lg_key, tuple) and len(lg_key) == 3 and lg_key[0] == "joint"):
                continue
            sp = lg_val.get("skeleton_path")
            if sp:
                skel_paths_seen.add(sp)
            samples = lg_val.get("joint_world_samples") or []
            if not samples:
                continue
            chosen_mat = samples[0][1]
            best_dist = float("inf")
            for tc_s, mat_s in samples:
                try:
                    t_val = 0.0 if tc_s.IsDefault() else float(tc_s.GetValue())
                except Exception:
                    t_val = 0.0
                d = abs(t_val - req_frame)
                if d < best_dist:
                    best_dist = d
                    chosen_mat = mat_s
            jp = chosen_mat.ExtractTranslation()
            exploded_anchors.append({
                "ruleId": lg_key[2],
                "jointWorld": [float(jp[0]), float(jp[1]), float(jp[2])],
                "explodedWorld": lg_val.get("exploded_pos"),
            })
        if skel_paths_seen and self.current_usd_stage is not None:
            try:
                from pxr import UsdSkel
                sc = UsdSkel.Cache()
                xc = UsdGeom.XformCache(Usd.TimeCode(req_frame))
                first_skel_path = next(iter(skel_paths_seen))
                skel_prim = self.current_usd_stage.GetPrimAtPath(first_skel_path)
                if skel_prim and skel_prim.IsValid():
                    sq = sc.GetSkelQuery(UsdSkel.Skeleton(skel_prim))
                    if sq:
                        j_order = sq.GetJointOrder()
                        j_xforms = sq.ComputeJointSkelTransforms(Usd.TimeCode(req_frame))
                        sw = xc.GetLocalToWorldTransform(skel_prim)
                        for j_name, j_xf in zip(j_order, j_xforms):
                            jw = Gf.Matrix4d(j_xf * sw)
                            p = jw.ExtractTranslation()
                            exploded_joints.append({
                                "name": str(j_name),
                                "world": [float(p[0]), float(p[1]), float(p[2])],
                            })
            except Exception:
                pass
        response = {
            "width": width,
            "projection": projection,
            "viewProjection": [list(row) for row in pose_vp],
            "explodedAnchors": exploded_anchors,
            "explodedJoints": exploded_joints,
            "poseBones": live_pose_bones,
            "height": height,
            "renderer": "OmniverseRTX",
            "interactive": interactive,
            "encoding": encoding,
            "nativePopupOpen": native_popup_open,
            "updateKind": self.last_update_kind,
            "rtxFullCompile": full_rtx_this_frame,
            "rtxFullCompileReason": getattr(self, "_last_full_rtx_reason", None),
            "rtxFullCompileCount": getattr(self, "_full_rtx_count", 0),
            "gpu": "NVIDIA RTX",
            "converged": converged,
            "instancerHandles": usd_graph.instancer_handles(self.current_usd_stage, request.get("frame", 0)) if graph and any(n.get('operation') == 'instancer' for n in graph.get('nodes', [])) else [],
            "pickedObject": usd_graph.instancer_pick_target(self.current_usd_stage, picked_prim, request.get("frame", 0)) if picked_prim and graph and any(n.get('operation') == 'instancer' for n in graph.get('nodes', [])) else None,
            "pickedPrim": picked_prim,
            "pickedMaterial": picked_material,
            "pickedPoint": picked_point,
            "pickedMirrorFrame": picked_mirror_frame,
            "pickedOrbit": picked_orbit,
            "pickedDistance": picked_distance,
            "transformEdit": transform_edit,
            "gizmoStrokeResult": self._eval_gizmo_stroke(request),
            "cameraAnchor": (lambda _active_gizmo: {
                "session": self.camera_fit_key[0], "fit": self.camera_fit_key[1],
                "center": list(self.camera_anchor[0]), "radius": self.camera_anchor[1],
                "translation": list(self.camera_anchor_translation or [0.0, 0.0, 0.0]),
                "transformTarget": _active_gizmo,
                "gizmoOffset": __import__("viewport_bounds").transform_gizmo_offset(
                    self.current_usd_stage,
                    graph,
                    _active_gizmo,
                    getattr(self, "live_transforms", None),
                    getattr(self, "live_grooms", None),
                    self.camera_anchor[0],
                    view_conversion=None,
                    frame=float(request.get("frame", 0)),
                ),
                "gizmoParentBasis": __import__("viewport_bounds").transform_gizmo_parent_basis(
                    _active_gizmo,
                    getattr(self, "live_grooms", None),
                    view_conversion=None,
                    frame=float(request.get("frame", 0)),
                ),
                "unitScale": (1.0 / max(1e-6, float(UsdGeom.GetStageMetersPerUnit(self.current_usd_stage) or 1.0))) if self.current_usd_stage else 1.0,
            })(transform_gizmo_translation(graph, request.get("transformGizmoNodeId"), request.get("transformEdit"))[0] or self.camera_anchor_target) if self.camera_fit_key[0] else None,
            "cameraSync": self._pending_camera_sync,
            "cameraTransform": getattr(self, "_last_camera_transform", None),
            "raySamples": {"current": display_samples, "target": target_spp},
            "frame": float(request.get("frame", 0)),
            "renderMs": render_ms,
            "hairSimMs": hair_sim_ms,
            "hairUploadMs": hair_upload_ms,
            "hairSolveStats": hair_stats,
            "groomEncodeMs": groom_encode_ms,
            "captureMs": capture_ms,
            "sceneMs": scene_ms,
            "stepMs": step_ms,
            "totalMs": round(total_ms, 2),
            "pngBytes": len(encoded_bytes),
            "upAxis": str(request.get("upAxis", "Y")).upper(),
            "graphStats": self.graph_stats,
            "missingAssets": self.material_diagnostics,
            "materialMode": "mixed" if self.material_fallbacks else "scene",
            "warnings": ([f"Selective fallback applied to {len(self.material_fallbacks)} material(s) with missing shader assets or invalid inputs"] if self.material_fallbacks else []) + fog.warnings(graph, "OmniverseRTX", render_mode),
            "steps": step_count,
            "vramUsedMb": vram_used,
            "vramTotalMb": vram_total,
            "cachedScenes": len(self.stage_pool),
            "timingMs": round(total_ms, 2),
            "stats": {
                "activeRenderer": "Omniverse RTX (NVIDIA ovrtx)",
                "device": "NVIDIA GeForce RTX 3090",
                "width": width,
                "height": height
            }
        }
        if facial_draw_result is not None:
            response["facialDrawResult"] = facial_draw_result
        if committed_groom_deltas is not None:
            response["hairGroomDeltas"] = committed_groom_deltas
            if committed_groom_node_id:
                response["hairGroomNodeId"] = committed_groom_node_id
            if committed_groom_handle:
                response["hairGroomGraphHandle"] = committed_groom_handle
        if committed_anatomy_fits:
            response["anatomyFits"] = committed_anatomy_fits
            response["anatomyFitNodeId"] = committed_anatomy_node_id
        if committed_cache_deltas is not None:
            response["cacheEditDeltas"] = committed_cache_deltas
            response["cacheEditMasks"] = committed_cache_masks
            if committed_cache_layer_id:
                response["cacheEditLayerId"] = committed_cache_layer_id
            if committed_cache_node_id:
                response["cacheEditNodeId"] = committed_cache_node_id
        if cache_sim_ms is not None:
            response["cacheSimMs"] = cache_sim_ms
        response["surfaceDots"] = projected_surface_dots
        self._pending_camera_sync = None
        self._last_interactive = interactive
        if hair_pinned_count is not None:
            response["hairPinnedCount"] = hair_pinned_count
        if binary_frame:
            response["_binary_bytes"] = encoded_bytes
        else:
            img_b64 = base64.b64encode(encoded_bytes).decode("ascii")
            response["image"] = f"data:{mime};base64,{img_b64}"
        if request.get("viewportImageId"):
            response["viewportImageId"] = request["viewportImageId"]
        if hair_brushed and self.last_brush_upload is not None and not request.get("pick") and not response["cameraSync"]:
            self.last_brush_frame = (usd_graph.groom_frame_view(request), response)
        if committed_groom_deltas is not None and self.pending_groom_graph is not None and not request.get("pick") and not response["cameraSync"]:
            self.pending_groom_frame = (
                usd_graph.groom_frame_view(request),
                {key: value for key, value in response.items()
                 if key not in ("hairGroomDeltas", "hairGroomNodeId", "hairGroomGraphHandle")},
            )
        if presented_popup:
            self._last_popup_response = {
                k: v for k, v in response.items()
                if k not in ("_binary_bytes", "image", "dataUrl", "cacheEditDeltas", "hairGroomDeltas", "anatomyFits")
            }
        return response


def viewport():
    global _viewport
    if _viewport is None:
        _viewport = OvrtxViewport()
    return _viewport


def close_viewport():
    global _viewport
    if _viewport is not None:
        _viewport.close()
        _viewport = None

import atexit
atexit.register(close_viewport)


def dispatch(request):
    operation = request.get("operation")

    if operation == "cloth_drape_to_pose":
        from cloth_drape import drape_to_pose

        return drape_to_pose(request["graph"], float(request.get("frame", 0)))

    if operation == "ping":
        return {"status": "ok", "worker": "ovrtx"}

    if operation == "capabilities":
        runtime = discover_ovrtx_runtime()
        return {
            "version": runtime.get("ovrtxVersion", "0.6.0"),
            "inspection": False,
            "viewport": bool(runtime.get("available", False)),
            "renderers": [
                {
                    "id": "OmniverseRTX",
                    "name": "Omniverse RTX (NVIDIA ovrtx)",
                    "support": "Standalone RTX Path Tracing / Real-Time"
                }
            ],
            "gpu": runtime.get("device", "NVIDIA RTX GPU"),
            "ovrtxRuntime": runtime
        }

    if operation == "clear_scene":
        viewport().clear_scene()
        usd_graph.clear_graph_caches()
        try:
            import hair_sim
            hair_sim.reset_hair_sessions()
        except Exception:
            pass
        try:
            import cache_edit as _ce
            _ce.reset_cache_sessions()
        except Exception:
            pass
        try:
            import fur_node as _fn
            _fn.reset_fur_mask_cache()
        except Exception:
            pass
        used_mb, total_mb = _query_gpu_vram()
        return {"cleared": True, "vramUsedMb": used_mb, "vramTotalMb": total_mb, "cachedScenes": 0}

    if operation == "reset_hair":
        try:
            _wdir = os.path.dirname(os.path.abspath(__file__))
            if _wdir not in sys.path:
                sys.path.insert(0, _wdir)
            import hair_sim
            hair_sim.reset_hair_sessions()
        except Exception:
            pass
        try:
            import cache_edit as _ce
            _ce.reset_cache_sessions()
        except Exception:
            pass
        vp = viewport()
        vp.last_graph_hash = None
        vp.pending_groom_graph = None
        vp.pending_groom_frame = None
        vp.last_brush_upload = None
        vp.last_brush_frame = None
        vp.prepared_hair_node_id = None
        vp.live_groom_modified = False
        vp._flush_stage_pool()
        return {"reset": True}

    if operation == "fur_mask_save":
        _wdir = os.path.dirname(os.path.abspath(__file__))
        if _wdir not in sys.path:
            sys.path.insert(0, _wdir)
        import fur_node
        res = fur_node.save_fur_mask_png(
            str(request.get("nodeId") or ""),
            str(request.get("assignmentId") or ""),
            str(request.get("destPath") or ""),
            int(request.get("resolution") or 1024),
        )
        return res

    if operation == "fur_mask_action":
        _wdir = os.path.dirname(os.path.abspath(__file__))
        if _wdir not in sys.path:
            sys.path.insert(0, _wdir)
        import fur_node
        vp = viewport()
        graph = getattr(vp, "_current_render_graph", None) or getattr(vp, "last_graph", None) or request.get("graph") or {}
        nid = str(request.get("nodeId") or "")
        fur_cfg = None
        for n in (graph.get("nodes") or []):
            if n.get("id") == nid and n.get("operation") == "fur":
                fur_cfg = n.get("fur")
                break
        if fur_cfg is None:
            fur_cfg = request.get("fur") or {}
        dep_paths = {d["id"]: d["path"] for d in (graph.get("dependencies") or []) if d.get("id") and d.get("path")}
        raw_frame = request.get("frame")
        frame_val = float(raw_frame) if isinstance(raw_frame, (int, float, str)) else 0.0
        res = fur_node.step_fur_mask_brush(
            vp.current_usd_stage,
            fur_cfg,
            dep_paths,
            nid,
            request,
            getattr(vp, "last_camera_basis", None) or {"origin": (0, 0, 1), "forward": (0, 0, -1), "right": (1, 0, 0), "up": (0, 1, 0)},
            frame=frame_val,
        )
        show_mask_on_mesh = bool(request.get("showMaskOnMesh", False))
        skip_overlay = bool(request.get("skipOverlay", False))
        force_overlay = bool(request.get("forceOverlay", False))
        mask_vis_toggle = (str(request.get("action") or "").lower() == "preview") and ("showMaskOnMesh" in request)
        if res.get("inlineMaskPng"):
            vp._fur_mask_last_inline_hash = hashlib.md5(str(res["inlineMaskPng"]).encode("ascii", errors="ignore")).hexdigest()
        if res.get("changed"):
            usd_graph.clear_graph_caches()
        if not skip_overlay and (res.get("changed") or mask_vis_toggle or force_overlay):
            hot_swapped = False
            if vp.stage is not None and vp.current_usd_stage is not None and isinstance(fur_cfg, dict):
                try:
                    import ovstage
                    from pxr import UsdShade
                    ov_stage = Usd.Stage.CreateInMemory()
                    _copy_stage_metrics(ov_stage, vp.current_usd_stage)
                    scratch_dir = os.path.join(tempfile.gettempdir(), "sublayer_ovrtx_fur")
                    os.makedirs(scratch_dir, exist_ok=True)
                    seq = getattr(vp, "_fur_mask_overlay_seq", 0) + 1
                    vp._fur_mask_overlay_seq = seq
                    # Deactivate the base stage's fur prims for this node
                    target_mesh_paths = []
                    for entry in (fur_cfg.get("grooms") or []):
                        if not isinstance(entry, dict) or not entry.get("enabled", True):
                            continue
                        op_str = str(entry.get("outputPrimPath") or "").strip()
                        if not op_str or not op_str.startswith("/"):
                            safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(entry.get("name") or "Fur"))
                            op_str = f"/Scene/{safe_name or 'Fur'}"
                        if vp.current_usd_stage.GetPrimAtPath(op_str).IsValid():
                            ov_stage.OverridePrim(op_str).SetActive(False)
                        m_str = str(entry.get("surfaceMeshPath") or "").strip()
                        if m_str and vp.current_usd_stage.GetPrimAtPath(m_str).IsValid():
                            target_mesh_paths.append(m_str)
                    fur_node.apply_fur(
                        ov_stage,
                        fur_cfg,
                        dep_paths=dep_paths,
                        node_id=nid,
                        mesh_stage=vp.current_usd_stage,
                        output_suffix=f"_live_{seq}",
                    )
                    # Optional 3D mesh mask visualization overlay (non-invasive surface dots;
                    # never overrides the target mesh's MDL/MaterialX shader)
                    if show_mask_on_mesh and target_mesh_paths:
                        aid = str(request.get("assignmentId") or "")
                        rec = fur_node._LIVE_FUR_MASKS.get((nid, aid))
                        if rec is not None and rec.get("img") is not None:
                            from pxr import Vt
                            mask_img = rec["img"]
                            if float(np.max(mask_img)) > 0.02:
                                dot_pts = []
                                dot_widths = []
                                xfc = UsdGeom.XformCache()
                                mpu = float(UsdGeom.GetStageMetersPerUnit(vp.current_usd_stage) or 1.0)
                                u_scale = 1.0 / max(mpu, 1e-6)
                                dot_h = 0.0025 * u_scale
                                dot_w = 0.0022 * u_scale
                                rng_vis = np.random.default_rng(4242)
                                for m_str in target_mesh_paths:
                                    m_prim = vp.current_usd_stage.GetPrimAtPath(m_str)
                                    if not m_prim or not m_prim.IsValid() or not m_prim.IsA(UsdGeom.Mesh):
                                        continue
                                    tris_m = usd_graph._triangulate_mesh_indices(m_prim)
                                    if tris_m.shape[0] == 0:
                                        continue
                                    tri_uvs_m = fur_node._read_mesh_tri_uvs(m_prim, tris_m)
                                    if tri_uvs_m is None:
                                        continue
                                    verts_m = usd_graph._evaluate_mesh_world_points(
                                        m_prim, Usd.TimeCode.Default(), xfc, None, rest_only=True
                                    )
                                    if verts_m.shape[0] == 0:
                                        continue
                                    # Sample triangle centroids against the mask
                                    c_uv = np.mean(tri_uvs_m, axis=1).astype(np.float32)
                                    m_vals = fur_node._sample_uv_image(mask_img, c_uv)
                                    active_t = np.flatnonzero(m_vals > 0.05)
                                    if len(active_t) == 0:
                                        continue
                                    if len(active_t) > 1600:
                                        active_t = rng_vis.choice(active_t, size=1600, replace=False)
                                    v0m = verts_m[tris_m[active_t, 0]]
                                    v1m = verts_m[tris_m[active_t, 1]]
                                    v2m = verts_m[tris_m[active_t, 2]]
                                    cent = (v0m + v1m + v2m) / 3.0
                                    nrm = np.cross(v1m - v0m, v2m - v0m)
                                    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                                    mv = np.clip(m_vals[active_t], 0.0, 1.0).astype(np.float32)
                                    # 4-CV tiny normal pins hovering 0.5mm off the surface
                                    p0 = cent + nrm * (0.0005 * u_scale)
                                    p3 = p0 + nrm * (dot_h * (0.35 + 0.65 * mv[:, None]))
                                    p1 = p0 * 0.67 + p3 * 0.33
                                    p2 = p0 * 0.33 + p3 * 0.67
                                    seg4 = np.stack([p0, p1, p2, p3], axis=1).astype(np.float32)
                                    dot_pts.append(seg4.reshape(-1, 3))
                                    w4 = np.repeat((dot_w * (0.5 + 0.5 * mv)).astype(np.float32), 4)
                                    dot_widths.append(w4)
                                if dot_pts:
                                    all_p = np.concatenate(dot_pts, axis=0)
                                    all_w = np.concatenate(dot_widths, axis=0)
                                    n_dots = len(all_p) // 4
                                    vis_path = f"/Scene/_SublayerFurMaskVis_{seq}"
                                    vis_c = UsdGeom.BasisCurves.Define(ov_stage, vis_path)
                                    vis_c.GetPrim().SetActive(True)
                                    UsdGeom.Xformable(vis_c.GetPrim()).SetResetXformStack(True)
                                    vis_c.CreateTypeAttr().Set(UsdGeom.Tokens.cubic)
                                    vis_c.CreateBasisAttr().Set(UsdGeom.Tokens.bspline)
                                    vis_c.CreateWrapAttr().Set(UsdGeom.Tokens.pinned)
                                    vis_c.CreateCurveVertexCountsAttr().Set(Vt.IntArray([4] * n_dots))
                                    vis_c.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(all_p))
                                    vis_c.CreateWidthsAttr().Set(Vt.FloatArray.FromNumpy(all_w))
                                    vis_c.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
                                    vis_c.CreateExtentAttr().Set(Vt.Vec3fArray([
                                        Gf.Vec3f(*all_p.min(axis=0).tolist()),
                                        Gf.Vec3f(*all_p.max(axis=0).tolist()),
                                    ]))
                                    mat_path = f"/Scene/_SublayerFurMaskVisMat_{seq}"
                                    mat = UsdShade.Material.Define(ov_stage, mat_path)
                                    surf = UsdShade.Shader.Define(ov_stage, f"{mat_path}/Surface")
                                    surf.CreateIdAttr("UsdPreviewSurface")
                                    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.95, 0.58))
                                    surf.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.12, 0.65, 0.38))
                                    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
                                    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
                                    UsdShade.MaterialBindingAPI.Apply(vis_c.GetPrim()).Bind(mat)
                    new_path = os.path.join(scratch_dir, f"orchflow_ovrtx_fur_{seq}_{uuid.uuid4().hex[:8]}.usdc")
                    ov_stage.GetRootLayer().Export(new_path)
                    prev_handle = getattr(vp, "_fur_mask_overlay_handle", None)
                    prev_path = getattr(vp, "_fur_mask_overlay_path", None)
                    if prev_handle is not None:
                        ovstage.population.remove_usd(vp.stage, prev_handle)
                    vp._fur_mask_overlay_handle = ovstage.population.add_usd_reference(vp.stage, new_path, "/")
                    vp._fur_mask_overlay_path = new_path
                    if prev_path and prev_path != new_path:
                        try:
                            os.remove(prev_path)
                        except OSError:
                            pass
                    vp.ordinal += 1
                    ovstage.population.apply_usd_changes(vp.stage, ordinal=vp.ordinal)
                    vp._viewport_camera_dirty = True
                    vp._write_viewport_resolution()
                    vp.stage.compute_hierarchy(
                        vp.ordinal,
                        vp.ordinal,
                        model=ovstage.HierarchyComputationModel.CPU_INCREMENTAL,
                    )
                    vp.stage.advance_write_floor(vp.ordinal).wait()
                    vp._pt_spp_at_one = True
                    vp._pt_stall_count = 0
                    hot_swapped = True
                except Exception as exc:
                    sys.stderr.write(f"[ovrtx] fur mask fast overlay failed: {exc}\n")
            if not hot_swapped and res.get("changed"):
                vp.last_graph_hash = None
                vp.last_static_scene_key = None
                vp._flush_stage_pool()
        return res

    if operation in ("render", "update_nvidia_materials"):
        return viewport().render(request)

    if operation == "render_output":
        return viewport().render_output(request)

    if operation == "globalskin_matches_prepared":
        return viewport().prepared_globalskin_matches(request)

    if operation == "scene_children":
        return viewport().scene_children(request)

    raise ValueError(f"Unsupported ovrtx worker operation: {operation}")


def respond(request):
    done = threading.Event()
    phase("starting request", report=False)
    watchdog = threading.Thread(target=request_watchdog, args=(done,), daemon=True)
    watchdog.start()
    try:
        result = dispatch(request)
        phase("request complete", report=False)
        return result
    except Exception as exc:
        import datetime, traceback
        traceback.print_exc(file=sys.stderr)
        try:
            base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
            log_dir = os.path.join(base, "Sublayer")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "worker-errors.log")
            if os.path.isfile(log_path) and os.path.getsize(log_path) > 2 * 1024 * 1024:
                backup = log_path + ".1"
                if os.path.isfile(backup):
                    os.remove(backup)
                os.replace(log_path, backup)
            op = request.get("operation", "render") if isinstance(request, dict) else "unknown"
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] ovrtx_worker op={op}: {exc}\n")
                f.write(traceback.format_exc() + "\n")
        except Exception:
            pass
        return {"error": str(exc)}
    finally:
        done.set()


if __name__ == "__main__":
    try:
        if "--serve" in sys.argv:
            sys.stdout = _LockedStdout(_RAW_STDOUT)
            # Configure standard IO line buffering
            if hasattr(sys.stdin, "reconfigure"):
                sys.stdin.reconfigure(line_buffering=True)
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    res = respond(req)
                except Exception as exc:
                    res = {"error": str(exc)}
                binary_bytes = res.get("_binary_bytes") if isinstance(res, dict) else None
                if binary_bytes is not None:
                    res = {key: value for key, value in res.items() if key != "_binary_bytes"}
                    res["binaryBytes"] = len(binary_bytes)
                    header = (_PROTOCOL + json.dumps(res) + "\n").encode("utf-8")
                    with _STDOUT_LOCK:
                        _RAW_STDOUT.flush()
                        _RAW_STDOUT.buffer.write(header)
                        _RAW_STDOUT.buffer.write(binary_bytes)
                        _RAW_STDOUT.buffer.flush()
                else:
                    _write_stdout_bytes((_PROTOCOL + json.dumps(res) + "\n").encode("utf-8"))
        else:
            req = json.load(sys.stdin)
            print(json.dumps(respond(req)))
    finally:
        close_viewport()
