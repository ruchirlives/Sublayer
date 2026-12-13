"""Unified Stage Diff Sync engine for Omniverse RTX (`ovstage`).

Instead of tearing down and repopulating the entire RTX scene on every graph
change (or maintaining fragile per-node delta workarounds), `OvstageSyncEngine`
tracks a lightweight per-prim snapshot of what is currently resident in `ovstage`
and diffs any newly compiled `Usd.Stage` against it:

  - Unchanged prims              -> 0 ms (untouched)
  - Points / skinned points only -> direct in-memory `write_attribute` (zero shader compile)
  - Xform only                   -> direct in-memory `write_attribute("omni:xform")` (zero shader compile)
  - Visibility / Delete / Switch -> keep prim resident & invisible via tiny overlay (<5 ms, instant reactivation)
  - Scalar Light / PostFX only   -> direct in-memory `write_attribute` (zero shader compile)
  - Truly new prims / topology / shader changes -> incremental `add_usd_reference` of ONLY the changed prims,
    keeping all other prims & compiled shaders warm in RTX.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


def _hash_array_fast(arr) -> str:
    if arr is None:
        return "none"
    n = len(arr)
    if n == 0:
        return "empty"
    h = hashlib.sha256()
    h.update(f"n={n};".encode("ascii"))
    try:
        import numpy as np

        np_arr = np.asarray(arr)
        raw = np_arr.tobytes()
        if len(raw) <= 131072:
            h.update(raw)
        else:
            step = max(1, len(raw) // 32768)
            h.update(raw[:16384])
            mid = len(raw) // 2
            h.update(raw[mid : mid + 16384])
            h.update(raw[-16384:])
            h.update(raw[::step])
    except Exception:
        h.update(repr(arr[: min(n, 16)]).encode("utf-8", errors="ignore"))
    return h.hexdigest()[:20]


def _xform_tuple(mat, resets: bool) -> tuple:
    vals = tuple(round(float(mat[r][c]), 6) for r in range(4) for c in range(4))
    return (vals, bool(resets))


def _is_internal_prim(path_str: str) -> bool:
    if not path_str or path_str == "/":
        return True
    if path_str == "/Render" or path_str.startswith("/Render/"):
        return True
    if path_str.startswith("/Scene/_OrchFlowCamera") or path_str.startswith("/_OrchFlowCamera"):
        return True
    return False


def _is_light_type(type_name: str) -> bool:
    return type_name.endswith("Light") or type_name in (
        "DistantLight",
        "SphereLight",
        "RectLight",
        "DiskLight",
        "CylinderLight",
        "DomeLight",
        "PortalLight",
    )


@dataclass
class PrimSnapshot:
    path: str
    type_name: str
    active: bool
    visibility: str  # "inherited" | "invisible"
    xform_sig: tuple | None = None
    topo_sig: str = ""
    points_sig: str = ""
    mat_binding: str = ""
    shader_sig: str = ""
    light_sig: str = ""
    light_scalars: dict[str, Any] = field(default_factory=dict)
    is_instance: bool = False


@dataclass
class StageDiff:
    is_noop: bool = False
    requires_full_repopulate: bool = False
    reason: str = ""
    points_changed: list[str] = field(default_factory=list)
    xform_changed: list[tuple[str, Any, bool]] = field(default_factory=list)
    hide_paths: list[str] = field(default_factory=list)
    show_paths: list[str] = field(default_factory=list)
    light_scalar_changed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    material_paths: list[str] = field(default_factory=list)
    binding_changed: list[tuple[str, str]] = field(default_factory=list)
    structural_paths: list[str] = field(default_factory=list)
    next_snapshots: dict[str, PrimSnapshot] = field(default_factory=dict)
    next_metrics: tuple[str, float] = ("Y", 1.0)


class OvstageSyncEngine:
    """Tracks resident prims in `ovstage` and computes minimal diffs against new `Usd.Stage`s."""

    def __init__(self):
        self.live_prims: dict[str, PrimSnapshot] = {}
        self.hidden_resident: set[str] = set()
        self.stage_metrics: tuple[str, float] | None = None
        self.incremental_handles: list[tuple[int, str | None]] = []

    def reset(self) -> None:
        self.live_prims.clear()
        self.hidden_resident.clear()
        self.stage_metrics = None
        self.incremental_handles.clear()

    def has_baseline(self) -> bool:
        return bool(self.live_prims) and self.stage_metrics is not None

    def snapshot_stage(
        self,
        stage,
        sample_frame: float,
        *,
        skinned_points_map: dict[str, Any] | None = None,
    ) -> tuple[dict[str, PrimSnapshot], tuple[str, float]]:
        """Capture a fast per-prim snapshot of all visible/active prims on `stage`."""
        from pxr import Usd, UsdGeom, UsdShade

        tc = Usd.TimeCode(float(sample_frame))
        xf_cache = UsdGeom.XformCache(tc)
        up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y")
        root_layer = stage.GetRootLayer()
        # fog.prepare_rtx_preview wraps the compiled stage in an anonymous `fog-rtx-preview.usda`
        # without authoring metersPerUnit (which defaults to 0.01 in USD). Read the underlying
        # authored metersPerUnit so switching between Light and Fog never triggers a false
        # stage-metrics-changed full RTX rebuild.
        mpu_val = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
        if root_layer and "fog-rtx-preview" in str(root_layer.identifier) and not root_layer.pseudoRoot.HasInfo("metersPerUnit"):
            from pxr import Sdf as _Sdf
            for sub_id in root_layer.subLayerPaths:
                sub_l = _Sdf.Layer.Find(sub_id)
                if sub_l is not None and sub_l.pseudoRoot.HasInfo("metersPerUnit"):
                    mpu_val = float(sub_l.pseudoRoot.GetInfo("metersPerUnit"))
                    break
        mpu = round(mpu_val, 6)
        metrics = (up_axis, mpu)
        snaps: dict[str, PrimSnapshot] = {}
        skinned_map = skinned_points_map or {}

        for prim in stage.Traverse():
            if prim.IsInstanceProxy():
                continue
            p_str = str(prim.GetPath())
            if _is_internal_prim(p_str):
                continue

            type_name = str(prim.GetTypeName() or "")
            # RTX strips UsdSkel/Camera prims (skinning is pushed via skinned_points_map on Mesh
            # prims, and camera rendering uses /Render/Camera), so adding/editing them must never
            # trigger a structural RTX rebuild.
            if type_name in ("SkelAnimation", "Skeleton", "Camera"):
                continue
            if type_name == "SkelRoot":
                type_name = "Xform"
            is_inst = bool(prim.IsInstance())

            vis = "inherited"
            if prim.IsA(UsdGeom.Imageable):
                try:
                    v_tok = UsdGeom.Imageable(prim).GetVisibilityAttr().Get(tc)
                    if str(v_tok) == "invisible":
                        vis = "invisible"
                except Exception:
                    pass

            xf_sig = None
            if prim.IsA(UsdGeom.Xformable):
                try:
                    mat, resets = xf_cache.GetLocalTransformation(prim)
                    xf_sig = _xform_tuple(mat, resets)
                except Exception:
                    pass

            topo_sig = ""
            pts_sig = ""
            if is_inst:
                # Instanceable Source prims hide their children from non-proxy Traverse().
                # Fingerprint the prototype subtree so swapping/editing a Source file or
                # toggling payloads is always detected instead of returning a false noop.
                proto = prim.GetPrototype()
                if proto and proto.IsValid():
                    p_h = hashlib.sha256()
                    for child in Usd.PrimRange(proto):
                        rel_p = str(child.GetPath().MakeRelativePath(proto.GetPath()))
                        p_h.update(rel_p.encode("utf-8"))
                        p_h.update(str(child.GetTypeName() or "").encode("utf-8"))
                        if child.IsA(UsdGeom.Mesh):
                            cm = UsdGeom.Mesh(child)
                            cpts = cm.GetPointsAttr().Get(tc)
                            cfvc = cm.GetFaceVertexCountsAttr().Get(tc)
                            p_h.update(_hash_array_fast(cpts).encode("ascii"))
                            p_h.update(_hash_array_fast(cfvc).encode("ascii"))
                        elif child.IsA(UsdGeom.BasisCurves):
                            cb = UsdGeom.BasisCurves(child)
                            p_h.update(_hash_array_fast(cb.GetPointsAttr().Get(tc)).encode("ascii"))
                        elif child.IsA(UsdGeom.PointInstancer):
                            cpi = UsdGeom.PointInstancer(child)
                            p_h.update(_hash_array_fast(cpi.GetPositionsAttr().Get(tc)).encode("ascii"))
                    topo_sig = f"INST:{p_h.hexdigest()[:20]}"
            elif prim.IsA(UsdGeom.Mesh):
                m = UsdGeom.Mesh(prim)
                pts_val = skinned_map.get(p_str)
                if pts_val is None:
                    pa = m.GetPointsAttr()
                    pts_val = pa.Get(tc) if pa else None
                pts_sig = _hash_array_fast(pts_val)
                fvc = m.GetFaceVertexCountsAttr().Get(tc)
                fvi = m.GetFaceVertexIndicesAttr().Get(tc)
                ori = str(m.GetOrientationAttr().Get(tc) or "")
                n_pts = len(pts_val) if pts_val is not None else 0
                topo_sig = f"M:{n_pts}:{_hash_array_fast(fvc)}:{_hash_array_fast(fvi)}:{ori}"
            elif prim.IsA(UsdGeom.BasisCurves):
                bc = UsdGeom.BasisCurves(prim)
                pa = bc.GetPointsAttr()
                pts_val = pa.Get(tc) if pa else None
                pts_sig = _hash_array_fast(pts_val)
                cvc = bc.GetCurveVertexCountsAttr().Get(tc)
                w_attr = bc.GetWidthsAttr()
                w_val = w_attr.Get(tc) if w_attr else None
                n_pts = len(pts_val) if pts_val is not None else 0
                topo_sig = f"C:{n_pts}:{_hash_array_fast(cvc)}:{_hash_array_fast(w_val)}"
            elif prim.IsA(UsdGeom.PointInstancer):
                pi = UsdGeom.PointInstancer(prim)
                pos = pi.GetPositionsAttr().Get(tc)
                ori = pi.GetOrientationsAttr().Get(tc)
                scl = pi.GetScalesAttr().Get(tc)
                pidx = pi.GetProtoIndicesAttr().Get(tc)
                dc_attr = prim.GetAttribute("primvars:displayColor")
                dc = dc_attr.Get(tc) if (dc_attr and dc_attr.HasAuthoredValue()) else None
                protos = [str(t) for t in pi.GetPrototypesRel().GetTargets()]
                n_inst = len(pos) if pos is not None else 0
                topo_sig = (
                    f"PI:{n_inst}:{_hash_array_fast(pos)}:{_hash_array_fast(ori)}:"
                    f"{_hash_array_fast(scl)}:{_hash_array_fast(pidx)}:{_hash_array_fast(dc)}:{','.join(protos)}"
                )

            mat_binding = ""
            if prim.IsA(UsdGeom.Imageable):
                try:
                    rel = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel()
                    targets = rel.GetTargets() if rel else []
                    if targets:
                        mat_binding = str(targets[0])
                except Exception:
                    pass

            shader_sig = ""
            if prim.IsA(UsdShade.Shader) or prim.IsA(UsdShade.Material):
                s_h = hashlib.sha256()
                for attr in prim.GetAuthoredAttributes():
                    an = attr.GetName()
                    if an.startswith("inputs:") or an.startswith("outputs:") or an == "info:id":
                        s_h.update(an.encode("utf-8"))
                        try:
                            conns = attr.GetConnections()
                            if conns:
                                s_h.update(str([str(c) for c in conns]).encode("utf-8"))
                            else:
                                s_h.update(repr(attr.Get(tc)).encode("utf-8", errors="ignore"))
                        except Exception:
                            pass
                shader_sig = s_h.hexdigest()[:20]

            light_sig = ""
            light_scalars: dict[str, Any] = {}
            if _is_light_type(type_name):
                l_h = hashlib.sha256()
                for attr in prim.GetAuthoredAttributes():
                    an = attr.GetName()
                    if not (an.startswith("inputs:") or an in ("intensity", "exposure", "color")):
                        continue
                    try:
                        val = attr.Get(tc)
                    except Exception:
                        continue
                    if an in ("inputs:intensity", "inputs:exposure", "intensity", "exposure") and isinstance(val, (int, float)):
                        light_scalars[an] = float(val)
                    elif an in ("inputs:color", "color") and val is not None and len(val) == 3:
                        light_scalars[an] = (float(val[0]), float(val[1]), float(val[2]))
                    else:
                        l_h.update(an.encode("utf-8"))
                        l_h.update(repr(val).encode("utf-8", errors="ignore"))
                light_sig = l_h.hexdigest()[:20]

            snaps[p_str] = PrimSnapshot(
                path=p_str,
                type_name=type_name,
                active=True,
                visibility=vis,
                xform_sig=xf_sig,
                topo_sig=topo_sig,
                points_sig=pts_sig,
                mat_binding=mat_binding,
                shader_sig=shader_sig,
                light_sig=light_sig,
                light_scalars=light_scalars,
                is_instance=is_inst,
            )

        return snaps, metrics

    def capture_baseline(
        self,
        stage,
        sample_frame: float,
        *,
        skinned_points_map: dict[str, Any] | None = None,
    ) -> None:
        snaps, metrics = self.snapshot_stage(stage, sample_frame, skinned_points_map=skinned_points_map)
        self.live_prims = snaps
        self.stage_metrics = metrics
        self.hidden_resident = {p for p, s in snaps.items() if s.visibility == "invisible"}

    def compute_diff(
        self,
        next_stage,
        sample_frame: float,
        *,
        skinned_points_map: dict[str, Any] | None = None,
    ) -> StageDiff:
        from pxr import Usd, UsdGeom

        if not self.has_baseline():
            return StageDiff(requires_full_repopulate=True, reason="no-baseline")

        next_snaps, next_metrics = self.snapshot_stage(
            next_stage, sample_frame, skinned_points_map=skinned_points_map
        )
        if next_metrics != self.stage_metrics:
            return StageDiff(
                requires_full_repopulate=True,
                reason=f"stage-metrics-changed ({self.stage_metrics} -> {next_metrics})",
                next_snapshots=next_snaps,
                next_metrics=next_metrics,
            )

        tc = Usd.TimeCode(float(sample_frame))
        xf_cache = UsdGeom.XformCache(tc)
        diff = StageDiff(next_snapshots=next_snaps, next_metrics=next_metrics)

        # 1. Check prims present in next_stage
        for p_str, ns in next_snaps.items():
            old = self.live_prims.get(p_str)
            if old is None:
                if ns.type_name in ("Material", "Shader"):
                    diff.material_paths.append(p_str)
                else:
                    # Brand new prim not yet resident in ovstage
                    diff.structural_paths.append(p_str)
                continue

            if old.type_name != ns.type_name or old.is_instance != ns.is_instance:
                diff.structural_paths.append(p_str)
                continue

            if old.topo_sig != ns.topo_sig:
                diff.structural_paths.append(p_str)
                continue

            if old.shader_sig != ns.shader_sig:
                if ns.type_name in ("Material", "Shader"):
                    diff.material_paths.append(p_str)
                else:
                    diff.structural_paths.append(p_str)
                continue

            if old.light_sig != ns.light_sig:
                diff.structural_paths.append(p_str)
                continue

            if old.mat_binding != ns.mat_binding:
                diff.binding_changed.append((p_str, ns.mat_binding))

            # Same resident prim: check fast in-memory attribute deltas
            if old.points_sig != ns.points_sig:
                diff.points_changed.append(p_str)

            if old.xform_sig != ns.xform_sig and ns.xform_sig is not None:
                prim = next_stage.GetPrimAtPath(p_str)
                if prim and prim.IsValid() and prim.IsA(UsdGeom.Xformable):
                    mat, resets = xf_cache.GetLocalTransformation(prim)
                    diff.xform_changed.append((p_str, mat, bool(resets)))

            if old.light_scalars != ns.light_scalars and ns.light_scalars:
                changed_scalars = {
                    k: v for k, v in ns.light_scalars.items() if old.light_scalars.get(k) != v
                }
                if changed_scalars:
                    diff.light_scalar_changed.append((p_str, changed_scalars))

            was_hidden = p_str in self.hidden_resident
            want_hidden = ns.visibility == "invisible"
            if want_hidden and not was_hidden:
                diff.hide_paths.append(p_str)
            elif (not want_hidden) and was_hidden:
                diff.show_paths.append(p_str)

        # 2. Check prims resident in ovstage that are absent/deactivated in next_stage:
        # Keep them resident in ovstage as invisible so switching back reactivates them in <5 ms!
        for p_str, old in self.live_prims.items():
            if p_str not in next_snaps and p_str not in self.hidden_resident:
                if old.type_name not in ("Material", "Shader", "Skeleton", "SkelAnimation"):
                    diff.hide_paths.append(p_str)

        diff.is_noop = (
            not diff.points_changed
            and not diff.xform_changed
            and not diff.hide_paths
            and not diff.show_paths
            and not diff.light_scalar_changed
            and not diff.material_paths
            and not diff.binding_changed
            and not diff.structural_paths
        )
        return diff

    def commit_diff(self, diff: StageDiff) -> None:
        """Update tracked resident prim state after a successful incremental sync."""
        for p_str, snap in diff.next_snapshots.items():
            self.live_prims[p_str] = snap
        for p_str in diff.hide_paths:
            self.hidden_resident.add(p_str)
        for p_str in diff.show_paths:
            self.hidden_resident.discard(p_str)
        self.stage_metrics = diff.next_metrics
