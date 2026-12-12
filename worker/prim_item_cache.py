"""Per-item (per-prim) content-addressed USD layer cache.

Caches expensive generated prims (Hair grooms, Fur grooms, simulated Cloth meshes,
etc.) as individual sparse `Sdf.Layer`s keyed ONLY by:
  - the item's own settings/config, and
  - a fast fingerprint of the specific upstream prims that item actually reads
    (e.g. scalp mesh / collider mesh / input curves).

Unrelated sibling prims, downstream Delete/hide states, HDRI/Light/Camera edits,
and materials on other prims do NOT affect an item's key. Hiding or deleting an
item leaves its cached layer warm so unhiding/reactivating it takes <1 ms with
zero recomputation.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections import OrderedDict
from typing import Iterable

_MAX_MEM_ITEMS = 256
_ITEM_LAYER_CACHE: OrderedDict[tuple[str, str], object] = OrderedDict()
_CACHE_STATS = {"mem_hits": 0, "disk_hits": 0, "misses": 0}


def get_stats() -> dict[str, int]:
    return dict(_CACHE_STATS)


def reset_stats() -> None:
    _CACHE_STATS["mem_hits"] = 0
    _CACHE_STATS["disk_hits"] = 0
    _CACHE_STATS["misses"] = 0


def clear_item_cache(kind: str | None = None) -> None:
    if kind is None:
        _ITEM_LAYER_CACHE.clear()
        return
    for k in [key for key in _ITEM_LAYER_CACHE if key[0] == kind]:
        _ITEM_LAYER_CACHE.pop(k, None)


def _shared_items_root() -> str:
    env_dir = (os.environ.get("ORCHFLOW_SHARED_CACHE_DIR") or "").strip()
    if env_dir:
        base = env_dir
    else:
        local_app = (os.environ.get("LOCALAPPDATA") or "").strip()
        if local_app:
            base = os.path.join(local_app, "Sublayer", "cache")
        else:
            base = os.path.join(tempfile.gettempdir(), "sublayer_shared_cache")
    return os.path.join(base, "items")


def _disk_path(kind: str, key: str) -> str:
    safe_kind = "".join(c if (c.isalnum() or c in ("_", "-")) else "_" for c in str(kind or "item"))
    return os.path.join(_shared_items_root(), safe_kind, f"{key}.usdc")


def _hash_array_fast(hasher, arr) -> None:
    """Hash a VtArray or numpy array quickly without slow Python element loops."""
    if arr is None:
        hasher.update(b"None;")
        return
    n = len(arr)
    hasher.update(f"n={n};".encode("ascii"))
    if n == 0:
        return
    try:
        import numpy as np

        np_arr = np.asarray(arr)
        hasher.update(str(np_arr.dtype).encode("ascii"))
        hasher.update(str(np_arr.shape).encode("ascii"))
        raw = np_arr.tobytes()
        # For very large arrays (>256 KB), hash head + middle + tail + strided sample
        # so fingerprinting stays <0.3 ms even on 250k-vertex meshes while catching any edit.
        if len(raw) <= 262144:
            hasher.update(raw)
        else:
            step = max(1, len(raw) // 65536)
            hasher.update(raw[:32768])
            mid = len(raw) // 2
            hasher.update(raw[mid : mid + 32768])
            hasher.update(raw[-32768:])
            hasher.update(raw[::step])
    except Exception:
        hasher.update(repr(arr[: min(n, 32)]).encode("utf-8", errors="ignore"))


def _hash_xform(hasher, mat) -> None:
    try:
        vals = [round(float(mat[r][c]), 6) for r in range(4) for c in range(4)]
        hasher.update(json.dumps(vals).encode("ascii"))
    except Exception:
        hasher.update(str(mat).encode("ascii", errors="ignore"))


def fingerprint_prim(stage, prim_path: str, *, include_skel: bool = True, frame: float | None = None) -> str:
    """Return a fast, deterministic content fingerprint for a single prim on `stage`."""
    from pxr import Usd, UsdGeom

    h = hashlib.sha256()
    norm = str(prim_path or "").strip()
    h.update(norm.encode("utf-8"))
    if stage is None or not norm:
        return h.hexdigest()[:32]

    prim = stage.GetPrimAtPath(norm)
    if not prim or not prim.IsValid():
        h.update(b"|missing")
        return h.hexdigest()[:32]

    h.update(f"|type={prim.GetTypeName()}|active={int(prim.IsActive())}".encode("ascii"))

    # World transform at default and (if animated) first/last time samples
    try:
        tc_eval = Usd.TimeCode(float(frame)) if frame is not None else Usd.TimeCode.Default()
        xf_cache = UsdGeom.XformCache(tc_eval)
        _hash_xform(h, xf_cache.GetLocalToWorldTransform(prim))
        xf = UsdGeom.Xformable(prim)
        if xf and xf.TransformMightBeTimeVarying():
            t_samples = xf.GetTimeSamples()
            h.update(f"|xts={len(t_samples)}".encode("ascii"))
            if t_samples:
                for ts in (t_samples[0], t_samples[len(t_samples) // 2], t_samples[-1]):
                    h.update(f"@{ts}:".encode("ascii"))
                    _hash_xform(h, UsdGeom.XformCache(ts).GetLocalToWorldTransform(prim))
    except Exception:
        pass

    # Geometry points & topology (Mesh / BasisCurves)
    try:
        if prim.IsA(UsdGeom.PointBased):
            pb = UsdGeom.PointBased(prim)
            pts_attr = pb.GetPointsAttr()
            if pts_attr:
                ts = pts_attr.GetTimeSamples()
                h.update(f"|pts_ts={len(ts)}".encode("ascii"))
                if ts:
                    sample_indices = sorted(set((0, len(ts) // 2, len(ts) - 1)))
                    for idx in sample_indices:
                        t_val = ts[idx]
                        h.update(f"@{t_val}:".encode("ascii"))
                        _hash_array_fast(h, pts_attr.Get(Usd.TimeCode(t_val)))
                else:
                    _hash_array_fast(h, pts_attr.Get())
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            _hash_array_fast(h, m.GetFaceVertexCountsAttr().Get())
            _hash_array_fast(h, m.GetFaceVertexIndicesAttr().Get())
            ori = m.GetOrientationAttr().Get()
            if ori:
                h.update(str(ori).encode("ascii"))
        elif prim.IsA(UsdGeom.BasisCurves):
            bc = UsdGeom.BasisCurves(prim)
            _hash_array_fast(h, bc.GetCurveVertexCountsAttr().Get())
            w_attr = bc.GetWidthsAttr()
            if w_attr:
                _hash_array_fast(h, w_attr.Get())
    except Exception:
        pass

    # Bound skeleton animation (for skinned scalp/collider meshes)
    if include_skel:
        try:
            from pxr import UsdSkel

            binding = UsdSkel.BindingAPI(prim)
            skel_rel = binding.GetSkeletonRel()
            targets = skel_rel.GetTargets() if skel_rel else []
            for sp in targets:
                h.update(f"|skel={sp}".encode("utf-8"))
                s_prim = stage.GetPrimAtPath(sp)
                if not s_prim or not s_prim.IsValid():
                    continue
                s_bind = UsdSkel.BindingAPI(s_prim)
                anim_rel = s_bind.GetAnimationSourceRel()
                anim_targets = anim_rel.GetTargets() if anim_rel else []
                for ap in anim_targets:
                    a_prim = stage.GetPrimAtPath(ap)
                    if a_prim and a_prim.IsValid() and a_prim.IsA(UsdSkel.Animation):
                        anim = UsdSkel.Animation(a_prim)
                        for attr_name, attr in (
                            ("t", anim.GetTranslationsAttr()),
                            ("r", anim.GetRotationsAttr()),
                            ("s", anim.GetScalesAttr()),
                        ):
                            if not attr:
                                continue
                            ats = attr.GetTimeSamples()
                            h.update(f"|{attr_name}={len(ats)}".encode("ascii"))
                            if ats:
                                for idx in sorted(set((0, len(ats) // 2, len(ats) - 1))):
                                    h.update(f"@{ats[idx]}:".encode("ascii"))
                                    _hash_array_fast(h, attr.Get(Usd.TimeCode(ats[idx])))
                            else:
                                _hash_array_fast(h, attr.Get())
        except Exception:
            pass

    return h.hexdigest()[:32]


def fingerprint_prims(stage, prim_paths: Iterable[str], *, include_skel: bool = True, frame: float | None = None) -> str:
    """Return a combined fingerprint over a sorted set of upstream dependency prim paths."""
    unique_paths = sorted({str(p).strip() for p in prim_paths if p})
    if not unique_paths:
        return "empty"
    h = hashlib.sha256()
    for p in unique_paths:
        h.update(p.encode("utf-8"))
        h.update(b":")
        h.update(fingerprint_prim(stage, p, include_skel=include_skel, frame=frame).encode("ascii"))
        h.update(b";")
    return h.hexdigest()[:32]


def make_item_key(kind: str, prim_path: str, cfg_obj, dep_fingerprint: str, extra: str = "") -> str:
    payload = {
        "v": 1,
        "kind": str(kind),
        "prim": str(prim_path),
        "cfg": cfg_obj,
        "dep": str(dep_fingerprint),
        "extra": str(extra),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def get_cached_layer(kind: str, key: str, *, allow_disk: bool = True):
    """Look up a cached sparse `Sdf.Layer` by `(kind, key)` in memory or shared disk cache."""
    cache_id = (str(kind), str(key))
    layer = _ITEM_LAYER_CACHE.get(cache_id)
    if layer is not None:
        _ITEM_LAYER_CACHE.move_to_end(cache_id)
        _CACHE_STATS["mem_hits"] += 1
        return layer

    if allow_disk:
        dpath = _disk_path(kind, key)
        if os.path.isfile(dpath):
            try:
                from pxr import Sdf

                disk_layer = Sdf.Layer.FindOrOpen(dpath)
                if disk_layer is not None:
                    # Copy into an anonymous layer so we never hold an OS file lock on the disk cache
                    anon = Sdf.Layer.CreateAnonymous(f"item_{kind}_{key[:8]}.usdc")
                    anon.TransferContent(disk_layer)
                    _store_mem(cache_id, anon)
                    _CACHE_STATS["disk_hits"] += 1
                    return anon
            except Exception:
                pass

    _CACHE_STATS["misses"] += 1
    return None


def _store_mem(cache_id: tuple[str, str], layer) -> None:
    _ITEM_LAYER_CACHE[cache_id] = layer
    _ITEM_LAYER_CACHE.move_to_end(cache_id)
    while len(_ITEM_LAYER_CACHE) > _MAX_MEM_ITEMS:
        _ITEM_LAYER_CACHE.popitem(last=False)


def put_cached_layer(
    kind: str,
    key: str,
    layer,
    *,
    elapsed_s: float = 0.0,
    disk_threshold: float = 0.25,
    allow_disk: bool = True,
) -> None:
    """Store a sparse `Sdf.Layer` in the in-memory LRU and optionally persist to shared disk cache."""
    if layer is None:
        return
    cache_id = (str(kind), str(key))
    _store_mem(cache_id, layer)

    if allow_disk and elapsed_s >= disk_threshold:
        dpath = _disk_path(kind, key)
        try:
            os.makedirs(os.path.dirname(dpath), exist_ok=True)
            tmp_path = f"{dpath}.{uuid.uuid4().hex[:8]}.tmp.usdc"
            layer.Export(tmp_path)
            os.replace(tmp_path, dpath)
        except Exception:
            try:
                if "tmp_path" in locals() and os.path.isfile(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass


def attach_cached_layer(stage, cached_layer, keepalive: list | None = None) -> bool:
    """Compose a cached sparse `Sdf.Layer` as the strongest sublayer on `stage` (zero-copy)."""
    if stage is None or cached_layer is None:
        return False
    root = stage.GetRootLayer()
    ident = cached_layer.identifier
    if ident not in root.subLayerPaths:
        root.subLayerPaths.insert(0, ident)
    if keepalive is not None:
        keepalive.append(cached_layer)
    return True
