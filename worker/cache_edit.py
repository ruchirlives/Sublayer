"""Cache Sculptor USD animation cache editor & GPU Cloth Physics Brush engine.

Provides:
- Non-destructive multi-layer USD mesh cache editing (`apply_cache_edit`) using
  an anonymous `cache_edit.usda` overlay layer (never modifies source files).
- Temporal influence curves (`smoothstep`, `gaussian`, `linear`, `constant`) across
  `frameRange`, `singleFrame`, and `allFrames` modes, plus temporal smoothing filter.
- Compact sparse delta and vertex mask zlib+base64 serialization for single-JSON storage.
- Interactive GPU-accelerated (NVIDIA Warp CUDA, with NumPy fallback) sculpt & cloth
  physics brush sessions (`step_cache_brush`, `export_session_cache_deltas`) supporting
  both Hydra Storm (session-layer live updates) and Omniverse RTX (zero-copy DLPack).
"""

from __future__ import annotations

import base64
import hashlib
import heapq
from itertools import chain
import math
import sys
import zlib
from collections import OrderedDict

import numpy as np

from hair_colliders import (
    _build_merged_collider_mesh,
    _build_skel_context,
    _compute_skinned_points,
    _points_to_world_np,
    _triangulate_mesh,
)


# ---------------------------------------------------------------------------
# Query matching & temporal weighting
# ---------------------------------------------------------------------------


def _mesh_query_matches(prim_path: str, query: str) -> bool:
    q = (query or "").strip()
    if not q or q == "*":
        return True
    if q == "__none__":
        return False
    tokens = [t.strip() for t in q.replace(";", ",").split(",") if t.strip()]
    if not tokens:
        return True
    pl = prim_path.lower()
    for tok in tokens:
        tl = tok.lower()
        if "*" in tl:
            parts = [p for p in tl.split("*") if p]
            pos = 0
            ok = True
            for part in parts:
                idx = pl.find(part, pos)
                if idx < 0:
                    ok = False
                    break
                pos = idx + len(part)
            if ok:
                return True
        elif pl == tl or pl.startswith(tl + "/") or tl in pl:
            return True
    return False


def compute_temporal_weight(frame: float, layer: dict) -> float:
    """Compute the [0, 1] temporal influence weight of `layer` at `frame`."""
    mode = str(layer.get("mode") or "frameRange")
    if mode == "allFrames":
        return 1.0
    center = float(layer.get("centerFrame", 0.0))
    if mode == "singleFrame":
        return 1.0 if abs(frame - center) <= 1.0e-4 else 0.0

    # mode == "frameRange"
    fade_in = max(0.0, float(layer.get("fadeIn", 8.0)))
    fade_out = max(0.0, float(layer.get("fadeOut", 8.0)))
    if abs(frame - center) <= 1.0e-5:
        t = 1.0
    elif frame < center:
        if fade_in <= 1.0e-5:
            return 0.0
        t = 1.0 - (center - frame) / fade_in
    else:
        if fade_out <= 1.0e-5:
            return 0.0
        t = 1.0 - (frame - center) / fade_out

    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0

    falloff = str(layer.get("falloff") or "smoothstep")
    if falloff == "constant":
        return 1.0
    if falloff == "linear":
        return float(t)
    if falloff == "gaussian":
        # Smooth bell curve normalized to 0 at t=0 and 1 at t=1
        sigma = 0.42
        g0 = math.exp(-0.5 / (sigma * sigma))
        g = math.exp(-0.5 * ((1.0 - t) / sigma) ** 2)
        return float(max(0.0, min(1.0, (g - g0) / (1.0 - g0))))
    # Default: smoothstep
    return float(t * t * (3.0 - 2.0 * t))


# ---------------------------------------------------------------------------
# Sparse delta & vertex mask codec
# ---------------------------------------------------------------------------


def encode_mesh_delta(delta_np: np.ndarray, eps: float = 1.0e-6) -> dict | None:
    """Encode an `(N, 3)` float32 local-space vertex delta into compact JSON dict."""
    arr = np.ascontiguousarray(delta_np, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        return None
    mag = np.max(np.abs(arr), axis=1)
    changed = np.flatnonzero(mag > eps).astype(np.uint32)
    if changed.size == 0:
        return None
    n = int(arr.shape[0])
    if changed.size * 4 < n:
        idx_bytes = zlib.compress(changed.tobytes(), level=6)
        val_bytes = zlib.compress(np.ascontiguousarray(arr[changed], dtype=np.float32).tobytes(), level=6)
        return {
            "count": n,
            "indicesZB64": base64.b64encode(idx_bytes).decode("ascii"),
            "deltasZB64": base64.b64encode(val_bytes).decode("ascii"),
        }
    val_bytes = zlib.compress(arr.tobytes(), level=6)
    return {
        "count": n,
        "deltasZB64": base64.b64encode(val_bytes).decode("ascii"),
    }


def decode_mesh_delta(entry: dict | None, expected_count: int) -> np.ndarray | None:
    """Decode a stored mesh delta entry into an `(expected_count, 3)` float32 array."""
    if not isinstance(entry, dict) or expected_count <= 0:
        return None
    if int(entry.get("count", -1)) != expected_count:
        return None
    deltas_b64 = entry.get("deltasZB64")
    if not isinstance(deltas_b64, str) or not deltas_b64:
        return None
    try:
        raw_vals = zlib.decompress(base64.b64decode(deltas_b64))
        vals = np.frombuffer(raw_vals, dtype=np.float32)
    except Exception:
        return None

    idx_b64 = entry.get("indicesZB64")
    if isinstance(idx_b64, str) and idx_b64:
        try:
            raw_idx = zlib.decompress(base64.b64decode(idx_b64))
            idx = np.frombuffer(raw_idx, dtype=np.uint32)
        except Exception:
            return None
        if vals.size != idx.size * 3:
            return None
        if idx.size > 0 and int(idx.max()) >= expected_count:
            return None
        out = np.zeros((expected_count, 3), dtype=np.float32)
        out[idx] = vals.reshape(-1, 3)
        return out

    if vals.size != expected_count * 3:
        return None
    return np.ascontiguousarray(vals.reshape(expected_count, 3), dtype=np.float32)


def encode_mesh_mask(mask_np: np.ndarray, eps: float = 1.0e-3) -> dict | None:
    """Encode an `(N,)` float32 vertex mask `[0, 1]` as compressed uint8."""
    arr = np.clip(np.asarray(mask_np, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 1 or arr.size == 0 or float(arr.max()) <= eps:
        return None
    q = np.rint(arr * 255.0).astype(np.uint8)
    raw = zlib.compress(q.tobytes(), level=6)
    return {
        "count": int(arr.size),
        "weightsZB64": base64.b64encode(raw).decode("ascii"),
    }


def decode_mesh_mask(entry: dict | None, expected_count: int) -> np.ndarray:
    """Decode a vertex mask entry into an `(expected_count,)` float32 array in `[0, 1]`."""
    zeros = np.zeros((expected_count,), dtype=np.float32)
    if not isinstance(entry, dict) or expected_count <= 0:
        return zeros
    if int(entry.get("count", -1)) != expected_count:
        return zeros
    b64 = entry.get("weightsZB64")
    if not isinstance(b64, str) or not b64:
        return zeros
    try:
        raw = zlib.decompress(base64.b64decode(b64))
        q = np.frombuffer(raw, dtype=np.uint8)
        if q.size != expected_count:
            return zeros
        return (q.astype(np.float32) / 255.0).copy()
    except Exception:
        return zeros


# ---------------------------------------------------------------------------
# Topology extraction (structural edges, interior bend hinges, 1-ring CSR)
# ---------------------------------------------------------------------------


def _extract_mesh_topology(verts_world: np.ndarray, tris: np.ndarray, seam_tol: float = 0.0):
    """Build structural edges, opposite-vertex bending pairs, and 1-ring CSR adjacency."""
    n_verts = int(verts_world.shape[0])
    tris_2d = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)

    # Structural edges (unique undirected pairs) and edge -> adjacent opposite vertices
    edge_to_opp: dict[tuple[int, int], list[int]] = {}
    adj_sets: list[set[int]] = [set() for _ in range(n_verts)]

    for t0, t1, t2 in tris_2d.tolist():
        if t0 == t1 or t1 == t2 or t2 == t0:
            continue
        adj_sets[t0].add(t1)
        adj_sets[t0].add(t2)
        adj_sets[t1].add(t0)
        adj_sets[t1].add(t2)
        adj_sets[t2].add(t0)
        adj_sets[t2].add(t1)
        for a, b, opp in ((t0, t1, t2), (t1, t2, t0), (t2, t0, t1)):
            key = (a, b) if a < b else (b, a)
            lst = edge_to_opp.get(key)
            if lst is None:
                edge_to_opp[key] = [opp]
            elif len(lst) < 2 and opp != lst[0]:
                lst.append(opp)

    edges_v0 = []
    edges_v1 = []
    bend_v0 = []
    bend_v1 = []
    for (a, b), opps in edge_to_opp.items():
        edges_v0.append(a)
        edges_v1.append(b)
        if len(opps) == 2:
            bend_v0.append(opps[0])
            bend_v1.append(opps[1])
    if seam_tol > 0.0:
        import cloth_proxy as cp

        for u, v in cp.detect_garment_seam_pairs(verts_world, tris_2d, seam_tol=seam_tol):
            key = (u, v) if u < v else (v, u)
            if key not in edge_to_opp:
                edges_v0.append(key[0])
                edges_v1.append(key[1])
                adj_sets[key[0]].add(key[1])
                adj_sets[key[1]].add(key[0])

    e0 = np.asarray(edges_v0, dtype=np.int32)
    e1 = np.asarray(edges_v1, dtype=np.int32)
    if e0.size > 0:
        e_rest = np.linalg.norm(verts_world[e1] - verts_world[e0], axis=1).astype(np.float32)
        e_rest = np.maximum(e_rest, 1.0e-6)
    else:
        e_rest = np.zeros((0,), dtype=np.float32)

    b0 = np.asarray(bend_v0, dtype=np.int32)
    b1 = np.asarray(bend_v1, dtype=np.int32)
    if b0.size > 0:
        b_rest = np.linalg.norm(verts_world[b1] - verts_world[b0], axis=1).astype(np.float32)
        b_rest = np.maximum(b_rest, 1.0e-6)
    else:
        b_rest = np.zeros((0,), dtype=np.float32)

    offsets = np.zeros((n_verts + 1,), dtype=np.int32)
    neighbors_list: list[int] = []
    for i, s in enumerate(adj_sets):
        neighbors_list.extend(sorted(s))
        offsets[i + 1] = len(neighbors_list)
    neighbors = np.asarray(neighbors_list, dtype=np.int32)

    return {
        "tris": np.ascontiguousarray(tris_2d.reshape(-1), dtype=np.int32),
        "edge_v0": e0,
        "edge_v1": e1,
        "edge_rest": e_rest,
        "bend_v0": b0,
        "bend_v1": b1,
        "bend_rest": b_rest,
        "adj_offsets": offsets,
        "adj_neighbors": neighbors,
    }


def _recompute_normals_cpu(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(pos, dtype=np.float32)
    t = tris.reshape(-1, 3)
    if t.shape[0] == 0:
        normals[:, 1] = 1.0
        return normals
    v0 = pos[t[:, 0]]
    v1 = pos[t[:, 1]]
    v2 = pos[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, t[:, 0], fn)
    np.add.at(normals, t[:, 1], fn)
    np.add.at(normals, t[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = lens[:, 0] > 1.0e-8
    normals[valid] /= lens[valid]
    normals[~valid] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return normals


# ---------------------------------------------------------------------------
# Full-Garment Temporal Cloth Simulation ("Simulate in Sublayer")
# ---------------------------------------------------------------------------

_CLOTH_SIM_CACHE: OrderedDict[str, tuple[list[float], list[np.ndarray]]] = OrderedDict()
_MAX_CLOTH_SIM_CACHE = 64
_CLOTH_PROXY_CACHE: OrderedDict[str, dict] = OrderedDict()
_CLOTH_LIVE_CACHE: dict[str, dict] = {}
_CLOTH_LIVE_RUNNERS: dict[str, dict] = {}
_CLOTH_LIVE_PHYSICS_RUNNERS: dict[str, dict] = {}
_LAST_CLOTH_SOLVER_INFO: str = ""


def get_last_cloth_solver_info() -> str:
    return _LAST_CLOTH_SOLVER_INFO


def clear_cloth_sim_cache(prim_paths: list[str] | None = None):
    """Clear interactive cloth simulation frame caches and live Warp solver runners."""
    if prim_paths is None:
        _CLOTH_LIVE_CACHE.clear()
        _CLOTH_LIVE_RUNNERS.clear()
        _CLOTH_LIVE_PHYSICS_RUNNERS.clear()
    else:
        for pp in prim_paths:
            _CLOTH_LIVE_CACHE.pop(pp, None)
            _CLOTH_LIVE_RUNNERS.pop(pp, None)
            _CLOTH_LIVE_PHYSICS_RUNNERS.pop(pp, None)


def _emit_cloth_status(phase: str):
    try:
        main_mod = sys.modules.get("__main__")
        fn = getattr(main_mod, "report_status", None)
        if callable(fn):
            fn(phase)
            return
        import usd_graph

        usd_graph.report_status(phase)
    except Exception:
        pass


def _cloth_proxy_target(cfg: dict) -> int:
    from cloth_proxy import TARGET_PROXY_NODES

    target = cfg.get("clothProxyTarget", TARGET_PROXY_NODES)
    if type(target) is not int or target not in (4000, 8000, 16000):
        raise ValueError("Cloth proxy target must be 4000, 8000, or 16000 vertices.")
    return target


def _get_cloth_sim_proxy(prim_path, points, tris, target, status_label, seam_tol: float = 0.0):
    import cloth_proxy as cp

    digest = hashlib.sha256()
    digest.update(b"seam-stitch-v1")
    digest.update(prim_path.encode("utf-8"))
    digest.update(target.to_bytes(4, "little"))
    digest.update(repr(round(float(seam_tol), 6)).encode("utf-8"))
    digest.update(points.tobytes())
    digest.update(np.ascontiguousarray(tris, dtype=np.int32).tobytes())
    key = digest.hexdigest()
    proxy = _CLOTH_PROXY_CACHE.get(key)
    if proxy is not None:
        _CLOTH_PROXY_CACHE.move_to_end(key)
        return proxy

    _emit_cloth_status(f"Cloth sim {status_label}: building proxy ({len(points):,} source verts, {target:,} target)...")
    proxy = cp.build_cloth_proxy(points, tris, target_nodes=target, seam_tol=seam_tol)
    _CLOTH_PROXY_CACHE[key] = proxy
    while len(_CLOTH_PROXY_CACHE) > 4:
        _CLOTH_PROXY_CACHE.popitem(last=False)
    return proxy


def _collect_collider_prims(stage, collider_query: str, exclude_path: str):
    from pxr import Usd, UsdGeom

    q = (collider_query or "").strip()
    if not q or q == "__none__":
        return []
    out = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pp = str(prim.GetPath())
        if pp == exclude_path:
            continue
        if _mesh_query_matches(pp, q):
            out.append(prim)
    return out


def _sample_collider_at_time(collider_prims, tc, skel_ctx):
    from pxr import UsdGeom

    if not collider_prims:
        return None, None
    xform_cache = UsdGeom.XformCache(tc)
    unbounded_min = np.array([-1.0e9, -1.0e9, -1.0e9], dtype=np.float32)
    unbounded_max = np.array([1.0e9, 1.0e9, 1.0e9], dtype=np.float32)
    c_pts, c_tris, _ = _build_merged_collider_mesh(
        collider_prims, tc, xform_cache, unbounded_min, unbounded_max, np, skel_ctx=skel_ctx
    )
    if c_pts is None or c_tris is None or c_pts.shape[0] == 0 or c_tris.size == 0:
        return None, None
    return np.ascontiguousarray(c_pts, dtype=np.float32), np.ascontiguousarray(c_tris, dtype=np.int32)


def _compute_lra_tethers(pos_world: np.ndarray, topo: dict, mask_np: np.ndarray):
    """Multi-source Dijkstra from pinned vertices (`mask >= 0.5`) for Long-Range Attachment tethers.

    Returns `(anchor_idx, tether_dist)` arrays so free cloth vertices can never stretch
    beyond their geodesic rest distance from the nearest pinned vertex.
    """
    n = int(pos_world.shape[0])
    anchors = np.full((n,), -1, dtype=np.int32)
    dists = np.full((n,), np.inf, dtype=np.float64)
    pinned = np.flatnonzero(mask_np >= 0.5)
    if pinned.size == 0 or n == 0:
        return anchors, np.zeros((n,), dtype=np.float32)

    offsets = topo["adj_offsets"]
    neighbors = topo["adj_neighbors"]
    heap: list[tuple[float, int, int]] = []
    for p_idx in pinned.tolist():
        dists[p_idx] = 0.0
        anchors[p_idx] = p_idx
        heapq.heappush(heap, (0.0, p_idx, p_idx))

    while heap:
        d, u, root = heapq.heappop(heap)
        if d > dists[u] + 1.0e-9:
            continue
        pu = pos_world[u]
        s0 = int(offsets[u])
        s1 = int(offsets[u + 1])
        for k in range(s0, s1):
            v = int(neighbors[k])
            pv = pos_world[v]
            dx = float(pv[0] - pu[0])
            dy = float(pv[1] - pu[1])
            dz = float(pv[2] - pu[2])
            nd = d + math.sqrt(dx * dx + dy * dy + dz * dz)
            if nd < dists[v]:
                dists[v] = nd
                anchors[v] = root
                heapq.heappush(heap, (nd, v, root))

    out_dists = np.where(np.isfinite(dists), dists, 0.0).astype(np.float32)
    return anchors, out_dists


def _effective_stage_meters_per_unit(stage) -> float:
    """Return authored metersPerUnit from stage or its sublayers, defaulting to 1.0 (meters)."""
    from pxr import UsdGeom

    if stage is None:
        return 1.0
    if UsdGeom.StageHasAuthoredMetersPerUnit(stage):
        v = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
        return v if v > 1.0e-6 else 1.0
    for layer in stage.GetLayerStack(includeSessionLayers=False):
        pr = layer.pseudoRoot
        if pr and pr.HasInfo("metersPerUnit"):
            v = float(pr.GetInfo("metersPerUnit") or 1.0)
            return v if v > 1.0e-6 else 1.0
    return 1.0


def _effective_cloth_unit_scale(stage, world_mat_np, sim_scale: float = 1.0) -> float:
    """Return world-units-per-meter for cloth physics, combining stage `metersPerUnit` with any
    order-of-magnitude unit-conversion transform on the cloth prim (e.g. a 100x Blender node on a
    `metersPerUnit=1.0` stage, or a 0.01x rescale on a cm stage).
    """
    mpu = _effective_stage_meters_per_unit(stage)
    stage_scale = 1.0 / max(1.0e-5, mpu)
    xform_scale = 1.0
    if world_mat_np is not None:
        try:
            det = abs(float(np.linalg.det(np.asarray(world_mat_np, dtype=np.float64)[:3, :3])))
            if det > 1.0e-18:
                s = det ** (1.0 / 3.0)
                if s >= 8.0 or s <= 0.125:
                    xform_scale = s
        except Exception:
            pass
    return stage_scale * xform_scale * max(1.0e-4, min(10000.0, float(sim_scale or 1.0)))


def _collider_is_animated(collider_prims, skel_ctx) -> bool:
    from pxr import UsdGeom
    from hair_colliders import _transform_might_be_time_varying

    if not collider_prims:
        return False
    if skel_ctx:
        return True
    for prim in collider_prims:
        mesh = UsdGeom.Mesh(prim)
        pts_attr = mesh.GetPointsAttr()
        if pts_attr and pts_attr.GetNumTimeSamples() > 1:
            return True
        if _transform_might_be_time_varying(prim):
            return True
    return False


def _simulate_cloth_mesh(stage, prim, cfg: dict, status_label: str = "", skin_binding=None):
    """Run GPU XPBD (with CPU fallback) full-garment cloth simulation for one USD Mesh prim.

    Returns `(sample_times, local_frame_pts)` where `sample_times` is a list of float
    frame numbers (or `[None]` for static mode) and `local_frame_pts` are `(N, 3)` float32
    arrays in the mesh prim's local USD space.
    """
    from pxr import Usd, UsdGeom

    prim_path = str(prim.GetPath())
    mesh = UsdGeom.Mesh(prim)
    pts_attr = mesh.GetPointsAttr()
    if not pts_attr:
        return [], []

    sim_mode = str(cfg.get("simMode") or "animated")
    start_f = int(round(float(cfg.get("simStartFrame", 0.0))))
    end_f = int(round(float(cfg.get("simEndFrame", 48.0))))
    if end_f < start_f:
        end_f = start_f
    fps = max(1.0, float(cfg.get("simFps", 24.0)))
    settle_steps = max(0, min(500, int(cfg.get("simSettleSteps", 12))))

    substeps = max(1, min(32, int(cfg.get("clothSubsteps", 4))))
    iterations = max(1, min(64, int(cfg.get("clothIterations", 8))))
    stretch_stiff = max(0.0, min(1.0, float(cfg.get("clothStretchStiffness", 0.95))))
    bend_stiff = max(0.0, min(1.0, float(cfg.get("clothBendStiffness", 0.35))))
    damping = max(0.0, min(0.95, float(cfg.get("clothDamping", 0.08))))
    sim_scale = max(1.0e-3, min(10000.0, float(cfg.get("clothSimScale", 1.0))))
    friction = max(0.0, min(1.0, float(cfg.get("clothFriction", 0.35))))
    air_drag = max(0.0, min(5.0, float(cfg.get("simAirDrag", 0.05))))
    wind_raw = cfg.get("simWind") or [0.0, 0.0, 0.0]
    self_col = bool(cfg.get("simSelfCollision", True))
    pin_to_collider = bool(cfg.get("simPinToCollider", True))
    collider_query = str(cfg.get("colliderQuery") or "__none__")
    cache_ver = int(cfg.get("simCacheVersion", 0) or 0)
    cloth_solver = str(cfg.get("clothSolver") or "style3d").strip().lower()
    proxy_target = _cloth_proxy_target(cfg)

    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y").upper()

    # Read start-frame mesh points & triangulation
    sample_times_in = list(pts_attr.GetTimeSamples())
    start_tc = Usd.TimeCode(float(start_f)) if sample_times_in or skin_binding is not None else Usd.TimeCode.Default()
    raw_start_pts = pts_attr.Get(start_tc)
    if not raw_start_pts:
        return [], []
    if skin_binding is not None:
        start_local_np = _require_skinned_cloth_points(mesh, skin_binding, start_tc)
    else:
        start_local_np = np.ascontiguousarray(raw_start_pts, dtype=np.float32)
    n_verts = int(start_local_np.shape[0])
    if n_verts == 0:
        return [], []

    xform_start = UsdGeom.XformCache(start_tc)
    _, tris = _triangulate_mesh(mesh, start_tc, xform_start, np)
    if tris is None or tris.size == 0:
        return [], []
    world_mat_start = np.asarray(xform_start.GetLocalToWorldTransform(prim), dtype=np.float32)
    inv_world_start = np.asarray(xform_start.GetLocalToWorldTransform(prim).GetInverse(), dtype=np.float32)
    pos_world_start = _points_to_world_np(start_local_np, world_mat_start, np)

    unit_scale = _effective_cloth_unit_scale(stage, world_mat_start, sim_scale)
    gravity_mag = float(cfg.get("clothGravity", 9.81)) * unit_scale
    margin = max(0.0, float(cfg.get("clothCollisionMargin", 0.004))) * unit_scale
    wind_vec = (
        float(wind_raw[0]) * unit_scale,
        float(wind_raw[1]) * unit_scale,
        float(wind_raw[2]) * unit_scale,
    )
    self_thick = max(0.0, float(cfg.get("simSelfThickness", 0.004))) * unit_scale
    gravity_vec = (0.0, 0.0, -gravity_mag) if up_axis == "Z" else (0.0, -gravity_mag, 0.0)

    # Vertex pin mask (from Cache Sculptor maskWeights, falling back to primvars:zbrush_mask if present)
    mask_map = cfg.get("maskWeights") if isinstance(cfg.get("maskWeights"), dict) else {}
    mask_entry = mask_map.get(prim_path)
    if mask_entry is not None:
        mask_np = decode_mesh_mask(mask_entry, n_verts)
    else:
        mask_np = None
        _mp = stage.GetPrimAtPath(prim_path)
        if _mp and _mp.IsValid():
            _zpv = UsdGeom.PrimvarsAPI(_mp).GetPrimvar("zbrush_mask")
            if _zpv and _zpv.HasValue():
                _zv = _zpv.Get()
                if _zv is not None and len(_zv) == n_verts:
                    mask_np = np.clip(np.asarray(_zv, dtype=np.float32), 0.0, 1.0)
        if mask_np is None:
            mask_np = decode_mesh_mask(None, n_verts)

    # Discover colliders
    collider_prims = _collect_collider_prims(stage, collider_query, prim_path)
    skel_ctx = _build_skel_context(stage) if collider_prims else None

    # Build deterministic LRU cache key
    h = hashlib.sha256()
    h.update(prim_path.encode("utf-8"))
    h.update(start_local_np.tobytes())
    h.update(world_mat_start.tobytes())
    h.update(np.ascontiguousarray(tris, dtype=np.int32).tobytes())
    h.update(mask_np.tobytes())
    params_sig = (
        sim_mode,
        start_f,
        end_f,
        round(fps, 4),
        settle_steps,
        substeps,
        iterations,
        round(stretch_stiff, 5),
        round(bend_stiff, 5),
        round(damping, 5),
        round(sim_scale, 5),
        round(gravity_mag, 5),
        round(margin, 6),
        round(friction, 5),
        round(air_drag, 5),
        tuple(round(v, 5) for v in wind_vec),
        self_col,
        round(self_thick, 6),
        pin_to_collider,
        collider_query,
        up_axis,
        cache_ver,
        cloth_solver,
        proxy_target,
    )
    h.update(repr(params_sig).encode("utf-8"))

    # Include start/end collider samples in cache key so animated collider changes invalidate cache
    c_pts_start, c_tris_start = _sample_collider_at_time(
        collider_prims, Usd.TimeCode(float(start_f)), skel_ctx
    )
    if c_pts_start is not None:
        h.update(c_pts_start.tobytes())
        h.update(c_tris_start.tobytes())
    if sim_mode == "animated" and end_f > start_f and collider_prims:
        c_pts_end, _ = _sample_collider_at_time(
            collider_prims, Usd.TimeCode(float(end_f)), skel_ctx
        )
        if c_pts_end is not None:
            h.update(c_pts_end.tobytes())
    pose_transition = bool(cfg.get("poseTransition")) and skin_binding is not None
    h.update(b"seam-stitch-v1")
    if pose_transition:
        h.update(b"sim-only-pose-drape-v3")
        for frame in range(start_f + 1, end_f + 1):
            pin_points = _require_skinned_cloth_points(mesh, skin_binding, Usd.TimeCode(frame))
            h.update(pin_points.tobytes())

    cache_key = h.hexdigest()
    cached = _CLOTH_SIM_CACHE.get(cache_key)
    if cached is not None:
        _CLOTH_SIM_CACHE.move_to_end(cache_key)
        times_c, frames_c = cached
        return list(times_c), [arr.copy() for arr in frames_c]

    import cloth_proxy as cp

    proxy_threshold = 120000 if cloth_solver == "style3d" else cp.PROXY_VERTEX_THRESHOLD
    use_proxy = n_verts > proxy_threshold
    seam_tol = 0.0025 * unit_scale
    proxy = None
    if use_proxy:
        proxy = _get_cloth_sim_proxy(prim_path, pos_world_start, tris, proxy_target, status_label, seam_tol=seam_tol)
        n_sim = proxy["n_proxy"]
        sim_pos_start = proxy["proxy_pos"]
        sim_mask = cp.aggregate_proxy_mask(mask_np, proxy["vert_to_cluster"], n_sim)
        topo = proxy
    else:
        n_sim = n_verts
        sim_pos_start = pos_world_start
        sim_mask = mask_np
        topo = _extract_mesh_topology(pos_world_start, tris, seam_tol=seam_tol)

    inv_mass_np = np.clip(1.0 - sim_mask, 0.0, 1.0).astype(np.float32)
    inv_mass_np[sim_mask >= 0.999] = 0.0

    import cloth_kernels as ck

    wp, dev = ck.get_warp()
    frame_list = [start_f] if sim_mode == "static" else list(range(start_f, end_f + 1))
    dt_sub = (1.0 / fps) / float(substeps)
    inv_dt_sub = 1.0 / max(1.0e-6, dt_sub)
    median_edge = float(np.median(topo["edge_rest"])) if topo["edge_rest"].size > 0 else 0.01 * unit_scale
    max_step = min(0.05 * unit_scale, max(median_edge * 1.0, 0.005 * unit_scale))
    max_speed = 6.0 * unit_scale
    settle_max_speed = 2.5 * unit_scale
    max_query_dist = max(0.25 * unit_scale, margin * 12.0)
    # Give coarse proxy extra clearance so chords between ~1.5cm proxy nodes don't cut into curved limbs
    proxy_margin = (margin + median_edge * 0.35) if use_proxy else margin
    pose_guide_radius = max(12.0 * margin, 2.0 * median_edge, 0.02 * unit_scale)

    out_times: list[float] = []
    out_local_frames: list[np.ndarray] = []

    if wp is not None and dev is not None:
        wp_pos = wp.array(sim_pos_start, dtype=wp.vec3, device=dev)
        wp_rest_pos = wp.array(sim_pos_start, dtype=wp.vec3, device=dev)
        wp_prev = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_vel = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_normals = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_pin_w = wp.array(sim_mask, dtype=float, device=dev)
        wp_pin_target = wp.array(sim_pos_start, dtype=wp.vec3, device=dev)
        wp_inv_mass = wp.array(inv_mass_np, dtype=float, device=dev)
        wp_local_out = wp.zeros(n_verts, dtype=wp.vec3, device=dev)
        wp_fine_start = wp.array(pos_world_start, dtype=wp.vec3, device=dev) if use_proxy else None
        wp_fine_out = wp.zeros(n_verts, dtype=wp.vec3, device=dev) if use_proxy else None
        wp_fine_pose = None
        wp_reference_fine = None
        wp_previous_skin = wp.array(sim_pos_start, dtype=wp.vec3, device=dev) if pose_transition else None
        wp_next_skin = wp.array(sim_pos_start, dtype=wp.vec3, device=dev) if pose_transition else None
        wp_fine_mask = wp.array(mask_np, dtype=float, device=dev) if use_proxy else None
        wp_bind_idx = wp.array(proxy["bind_idx"], dtype=int, device=dev) if use_proxy else None
        wp_bind_w = wp.array(proxy["bind_w"], dtype=float, device=dev) if use_proxy else None
        wp_proxy_rot = wp.zeros(n_sim, dtype=wp.mat33, device=dev) if use_proxy else None
        wp_tris = wp.array(topo["tris"], dtype=int, device=dev)
        wp_e0 = wp.array(topo["edge_v0"], dtype=int, device=dev)
        wp_e1 = wp.array(topo["edge_v1"], dtype=int, device=dev)
        wp_erest = wp.array(topo["edge_rest"], dtype=float, device=dev)
        wp_b0 = wp.array(topo["bend_v0"], dtype=int, device=dev)
        wp_b1 = wp.array(topo["bend_v1"], dtype=int, device=dev)
        wp_brest = wp.array(topo["bend_rest"], dtype=float, device=dev)
        wp_adj_off = wp.array(topo["adj_offsets"], dtype=int, device=dev)
        wp_adj_nbr = wp.array(topo["adj_neighbors"], dtype=int, device=dev)
        wp_corr_sum = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_corr_cnt = wp.zeros(n_sim, dtype=int, device=dev)

        n_tris = int(topo["tris"].size // 3)
        n_edges = int(topo["edge_v0"].size)
        n_bends = int(topo["bend_v0"].size)
        g_vec = wp.vec3(*gravity_vec)
        w_vec = wp.vec3(*wind_vec)

        tether_anchors_np, tether_dists_np = _compute_lra_tethers(sim_pos_start, topo, sim_mask)
        has_lra = bool(np.any(tether_anchors_np >= 0))
        wp_tether_anchor = wp.array(tether_anchors_np, dtype=int, device=dev) if has_lra else None
        wp_tether_dist = wp.array(tether_dists_np, dtype=float, device=dev) if has_lra else None
        lra_allowance = max(0.005, (1.0 - stretch_stiff) * 0.15 + 0.01)
        # Keep total stretch work per frame bounded as substeps increases (smaller dt already
        # increases effective XPBD stiffness quadratically).
        sim_stretch_iters = (
            max(20, min(64, int(round((iterations * 8) * (4.0 / max(1, substeps))))))
            if stretch_stiff > 0.0
            else 0
        )
        sim_bend_iters = max(1, min(4, iterations // 3)) if bend_stiff > 0.0 else 0

        hash_grid = None
        global _LAST_CLOTH_SOLVER_INFO
        newton_solver = None
        if cloth_solver in ("style3d", "newton"):
            try:
                import cloth_newton as cn

                if cloth_solver == "style3d":
                    panel_verts, panel_indices = (None, None)
                    if not use_proxy:
                        orient = mesh.GetOrientationAttr().Get(start_tc)
                        panel_verts, panel_indices = cn.extract_usd_uv_panels(
                            mesh,
                            pos_world_start,
                            start_tc,
                            flip_winding=(orient == UsdGeom.Tokens.leftHanded),
                        )
                    newton_solver = cn.NewtonStyle3DClothSolver(
                        sim_pos_start,
                        topo["tris"],
                        panel_verts=panel_verts,
                        panel_indices=panel_indices,
                        stretch_stiff=stretch_stiff,
                        bend_stiff=bend_stiff,
                        damping=damping,
                        air_drag=air_drag,
                        unit_scale=unit_scale,
                        up_axis=up_axis,
                        gravity_vec=gravity_vec,
                        iterations=iterations,
                        self_collision=self_col,
                        self_thickness=self_thick,
                    )
                    uv_tag = "UV" if newton_solver.using_uv_panels else "3D"
                    _LAST_CLOTH_SOLVER_INFO = f"Style3D ({uv_tag}, {n_sim:,}v{' proxy' if use_proxy else ''})"
                else:
                    newton_solver = cn.NewtonClothSolver(
                        sim_pos_start,
                        topo["tris"],
                        stretch_stiff=stretch_stiff,
                        bend_stiff=bend_stiff,
                        damping=damping,
                        air_drag=air_drag,
                        unit_scale=unit_scale,
                        up_axis=up_axis,
                        gravity_vec=gravity_vec,
                        iterations=iterations,
                        self_collision=self_col,
                        self_thickness=self_thick,
                    )
                    _LAST_CLOTH_SOLVER_INFO = f"Newton VBD ({n_sim:,}v{' proxy' if use_proxy else ''})"
                newton_solver.sync_mask_from_inv_mass(wp_inv_mass)
            except Exception as _ns_err:
                sys.stderr.write(f"[ClothSim] {cloth_solver} init failed ({_ns_err}), falling back\n")
                newton_solver = None
                _LAST_CLOTH_SOLVER_INFO = f"XPBD fallback ({n_sim:,}v)"
        else:
            _LAST_CLOTH_SOLVER_INFO = f"Warp XPBD ({n_sim:,}v{' proxy' if use_proxy else ''})"

        if newton_solver is None and self_col and self_thick > 1.0e-6:
            hash_grid = wp.HashGrid(dim_x=64, dim_y=64, dim_z=64, device=dev)

        # Initialize start-frame collider mesh & collider-bound pins
        wp_col_pts = None
        wp_col_tris = None
        wp_col_mesh = None
        wp_col_pts_a = None
        wp_col_pts_b = None
        wp_pin_face = wp.full(n_sim, -1, dtype=int, device=dev)
        wp_pin_uv = wp.zeros(n_sim, dtype=wp.vec2, device=dev)
        wp_pin_offset = wp.zeros(n_sim, dtype=float, device=dev)
        has_bound_pins = False

        if c_pts_start is not None and c_tris_start is not None:
            wp_col_pts = wp.array(c_pts_start, dtype=wp.vec3, device=dev)
            wp_col_tris = wp.array(c_tris_start, dtype=int, device=dev)
            wp_col_mesh = wp.Mesh(points=wp_col_pts, indices=wp_col_tris)
            wp_col_pts_a = wp.array(c_pts_start, dtype=wp.vec3, device=dev)
            wp_col_pts_b = wp.array(c_tris_start, dtype=wp.vec3, device=dev) if False else wp.array(c_pts_start, dtype=wp.vec3, device=dev)
            if pin_to_collider and float(sim_mask.max()) > 1.0e-4:
                wp.launch(
                    ck.cloth_bind_collider_pins_kernel,
                    dim=n_sim,
                    inputs=[
                        wp_pos,
                        wp_pin_w,
                        wp_col_mesh.id,
                        margin,
                        max_query_dist,
                        wp_pin_face,
                        wp_pin_uv,
                        wp_pin_offset,
                    ],
                    device=dev,
                )
                has_bound_pins = True

        def _run_substep(col_mesh_ref, step_dt, step_inv_dt, step_damping=damping, step_max_speed=max_speed, rebuild_hash=True, is_settle=False):
            if col_mesh_ref is not None and has_bound_pins:
                wp.launch(
                    ck.cloth_eval_collider_pins_kernel,
                    dim=n_sim,
                    inputs=[
                        wp_pin_w,
                        wp_pin_face,
                        wp_pin_uv,
                        wp_pin_offset,
                        col_mesh_ref.id,
                        wp_pin_target,
                    ],
                    device=dev,
                )
            wp_normals.zero_()
            if n_tris > 0:
                wp.launch(
                    ck.accum_face_normals_kernel,
                    dim=n_tris,
                    inputs=[wp_pos, wp_tris, wp_normals],
                    device=dev,
                )
            wp.launch(
                ck.normalize_normals_kernel,
                dim=n_sim,
                inputs=[wp_normals],
                device=dev,
            )
            if newton_solver is not None:
                newton_solver.step_sim(
                    step_dt,
                    wp_pin_w=wp_pin_w,
                    wp_pin_target=wp_pin_target,
                    wp_inv_mass=wp_inv_mass,
                    wp_normals=wp_normals,
                    wind_vec=wind_vec,
                    air_drag=air_drag,
                    damping=step_damping,
                    max_speed=step_max_speed,
                    collider_mesh_id=col_mesh_ref.id if col_mesh_ref is not None else None,
                    margin=proxy_margin,
                    friction=friction,
                    max_query_dist=max_query_dist,
                    is_settle=is_settle,
                    wp_e0=wp_e0 if n_edges > 0 else None,
                    wp_e1=wp_e1 if n_edges > 0 else None,
                    wp_erest=wp_erest if n_edges > 0 else None,
                    wp_corr_sum=wp_corr_sum,
                    wp_corr_cnt=wp_corr_cnt,
                    wp_tether_anchor=wp_tether_anchor if has_lra else None,
                    wp_tether_dist=wp_tether_dist if has_lra else None,
                    max_step=max_step,
                    stretch_stiff=stretch_stiff,
                )
                wp.copy(wp_pos, newton_solver.get_positions_wp())
                return
            wp.launch(
                ck.cloth_sim_predict_kernel,
                dim=n_sim,
                inputs=[
                    wp_pos,
                    wp_prev,
                    wp_vel,
                    wp_normals,
                    wp_pin_w,
                    wp_pin_target,
                    g_vec,
                    w_vec,
                    air_drag,
                    step_dt,
                    step_damping,
                    step_max_speed,
                ],
                device=dev,
            )
            # Note: cloth_apply_jacobi_kernel clears corr_sum & corr_count per vertex,
            # so we only zero once before the constraint loop instead of every iteration.
            wp_corr_sum.zero_()
            wp_corr_cnt.zero_()
            # 1. Dedicated inextensible structural stretch passes (with midpoint collider projection
            #    so stretch wraps cloth around curved limbs instead of pulling through the body)
            if n_edges > 0 and sim_stretch_iters > 0:
                mid_it = sim_stretch_iters // 2
                for s_it in range(sim_stretch_iters):
                    wp.launch(
                        ck.cloth_stretch_jacobi_kernel,
                        dim=n_edges,
                        inputs=[
                            wp_pos,
                            wp_inv_mass,
                            wp_e0,
                            wp_e1,
                            wp_erest,
                            wp_corr_sum,
                            wp_corr_cnt,
                            stretch_stiff,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=n_sim,
                        inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 1.65, max_step],
                        device=dev,
                    )
                    if col_mesh_ref is not None and s_it == mid_it:
                        wp.launch(
                            ck.cloth_collider_kernel,
                            dim=n_sim,
                            inputs=[
                                wp_pos,
                                wp_prev,
                                wp_inv_mass,
                                col_mesh_ref.id,
                                proxy_margin,
                                friction,
                                max_query_dist,
                            ],
                            device=dev,
                        )
            # 2. Separate bending hinge passes for crisp cloth folds
            if n_bends > 0 and sim_bend_iters > 0:
                for _ in range(sim_bend_iters):
                    wp.launch(
                        ck.cloth_bend_jacobi_kernel,
                        dim=n_bends,
                        inputs=[
                            wp_pos,
                            wp_inv_mass,
                            wp_b0,
                            wp_b1,
                            wp_brest,
                            wp_corr_sum,
                            wp_corr_cnt,
                            bend_stiff,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=n_sim,
                        inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 0.65, max_step],
                        device=dev,
                    )
            # 3. Quick stretch cleanup + Long-Range Attachment (LRA) inextensibility tether
            if n_edges > 0 and stretch_stiff > 0.0:
                for _ in range(8):
                    wp.launch(
                        ck.cloth_stretch_jacobi_kernel,
                        dim=n_edges,
                        inputs=[
                            wp_pos,
                            wp_inv_mass,
                            wp_e0,
                            wp_e1,
                            wp_erest,
                            wp_corr_sum,
                            wp_corr_cnt,
                            stretch_stiff,
                        ],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=n_sim,
                        inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 1.65, max_step],
                        device=dev,
                    )
            if has_lra and wp_tether_anchor is not None and wp_tether_dist is not None:
                wp.launch(
                    ck.cloth_lra_tether_kernel,
                    dim=n_sim,
                    inputs=[wp_pos, wp_inv_mass, wp_tether_anchor, wp_tether_dist, lra_allowance],
                    device=dev,
                )
            if hash_grid is not None:
                if rebuild_hash:
                    hash_grid.build(points=wp_pos, radius=self_thick)
                wp.launch(
                    ck.cloth_self_collision_kernel,
                    dim=n_sim,
                    inputs=[
                        hash_grid.id,
                        wp_pos,
                        wp_rest_pos,
                        wp_inv_mass,
                        wp_adj_off,
                        wp_adj_nbr,
                        wp_corr_sum,
                        wp_corr_cnt,
                        self_thick,
                    ],
                    device=dev,
                )
                wp.launch(
                    ck.cloth_apply_jacobi_kernel,
                    dim=n_sim,
                    inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 0.5, min(max_step, self_thick * 0.5)],
                    device=dev,
                )
            if col_mesh_ref is not None:
                wp.launch(
                    ck.cloth_collider_kernel,
                    dim=n_sim,
                    inputs=[
                        wp_pos,
                        wp_prev,
                        wp_inv_mass,
                        col_mesh_ref.id,
                        proxy_margin,
                        friction,
                        max_query_dist,
                    ],
                    device=dev,
                )
            wp.launch(
                ck.cloth_sim_update_vel_kernel,
                dim=n_sim,
                inputs=[wp_pos, wp_prev, wp_vel, wp_inv_mass, step_inv_dt, step_damping * 0.25, step_max_speed],
                device=dev,
            )

        wp_fine_inv_mass = wp.array(np.clip(1.0 - mask_np, 0.0, 1.0).astype(np.float32), dtype=float, device=dev) if use_proxy else None

        def _read_local_frame(inv_mat_np):
            src_world = wp_pos
            if use_proxy:
                wp.launch(
                    ck.cloth_compute_proxy_rotations_kernel,
                    dim=n_sim,
                    inputs=[wp_rest_pos, wp_pos, wp_adj_off, wp_adj_nbr, wp_proxy_rot],
                    device=dev,
                )
                wp.launch(
                    ck.cloth_reconstruct_fine_kernel,
                    dim=n_verts,
                    inputs=[
                        wp_fine_start,
                        wp_fine_out,
                        wp_fine_mask,
                        wp_rest_pos,
                        wp_pos,
                        wp_proxy_rot,
                        wp_bind_idx,
                        wp_bind_w,
                    ],
                    device=dev,
                )
                if wp_fine_pose is not None:
                    # Keep the simulated residual and remove the deformation
                    # error the proxy would introduce even with no physics.
                    wp.launch(
                        ck.cloth_compute_proxy_rotations_kernel,
                        dim=n_sim,
                        inputs=[wp_rest_pos, wp_pin_target, wp_adj_off, wp_adj_nbr, wp_proxy_rot],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_reconstruct_fine_kernel,
                        dim=n_verts,
                        inputs=[wp_fine_start, wp_reference_fine, wp_fine_mask,
                                wp_rest_pos, wp_pin_target, wp_proxy_rot, wp_bind_idx, wp_bind_w],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_apply_pose_residual_kernel,
                        dim=n_verts,
                        inputs=[wp_fine_pose, wp_reference_fine, wp_fine_out],
                        device=dev,
                    )
                if wp_col_mesh is not None and wp_fine_inv_mass is not None:
                    # The reconstructed mesh only needs near-surface cleanup. Deep
                    # queries here bypass the solver and can separate adjacent vertices.
                    fine_query = min(max_query_dist, margin) if cloth_solver == "style3d" and newton_solver is not None else max_query_dist
                    wp.launch(
                        ck.cloth_collider_kernel,
                        dim=n_verts,
                        inputs=[
                            wp_fine_out,
                            wp_fine_out,
                            wp_fine_inv_mass,
                            wp_col_mesh.id,
                            margin,
                            0.0,
                            fine_query,
                        ],
                        device=dev,
                    )
                src_world = wp_fine_out
            m0 = wp.vec3(float(inv_mat_np[0, 0]), float(inv_mat_np[0, 1]), float(inv_mat_np[0, 2]))
            m1 = wp.vec3(float(inv_mat_np[1, 0]), float(inv_mat_np[1, 1]), float(inv_mat_np[1, 2]))
            m2 = wp.vec3(float(inv_mat_np[2, 0]), float(inv_mat_np[2, 1]), float(inv_mat_np[2, 2]))
            t = wp.vec3(float(inv_mat_np[3, 0]), float(inv_mat_np[3, 1]), float(inv_mat_np[3, 2]))
            wp.launch(
                ck.world_to_local_kernel,
                dim=n_verts,
                inputs=[src_world, wp_local_out, m0, m1, m2, t],
                device=dev,
            )
            return np.ascontiguousarray(wp_local_out.numpy(), dtype=np.float32)

        # Preroll / static settle at start frame
        prefix = f"Cloth sim {status_label}" if status_label else "Cloth sim"
        preroll = max(1, settle_steps) if sim_mode == "static" else settle_steps
        if preroll > 0:
            _emit_cloth_status(f"{prefix}: settling ({preroll} steps)...")
            settle_damp = max(damping, 0.35)
            for p_i in range(preroll):
                _run_substep(wp_col_mesh, dt_sub, inv_dt_sub, settle_damp, settle_max_speed, rebuild_hash=(p_i % 2 == 0), is_settle=True)
            wp_vel.zero_()
            if newton_solver is not None:
                newton_solver.state_0.particle_qd.zero_()

        if sim_mode == "static":
            out_times.append(float(start_f))
            out_local_frames.append(_read_local_frame(inv_world_start))
        else:
            out_times.append(float(start_f))
            out_local_frames.append(_read_local_frame(inv_world_start))
            col_animated = _collider_is_animated(collider_prims, skel_ctx)
            prev_col_pts = c_pts_start
            prev_col_tris = c_tris_start
            total_frames = max(1, len(frame_list) - 1)
            for idx_f, f in enumerate(frame_list[1:], start=1):
                if idx_f == 1 or idx_f % 8 == 0 or idx_f == total_frames:
                    _emit_cloth_status(f"{prefix}: frame {f}/{end_f}...")
                tc_f = Usd.TimeCode(float(f))
                # Update non-collider pin targets if cloth itself is animated upstream
                if pose_transition:
                    posed = _require_skinned_cloth_points(mesh, skin_binding, tc_f)
                    world = np.asarray(UsdGeom.XformCache(tc_f).GetLocalToWorldTransform(prim))
                    skin_world = _points_to_world_np(posed, world, np)
                    if use_proxy and proxy is not None:
                        skin_world = cp.recompute_proxy_positions(
                            skin_world, proxy["vert_to_cluster"], proxy["cluster_counts"], n_sim,
                        )
                    wp_next_skin.assign(skin_world)
                elif not has_bound_pins and sample_times_in and float(sim_mask.max()) > 1.0e-4:
                    raw_f = pts_attr.Get(tc_f)
                    if raw_f is not None and len(raw_f) == n_verts:
                        xf_f = UsdGeom.XformCache(tc_f)
                        wm_f = np.asarray(xf_f.GetLocalToWorldTransform(prim), dtype=np.float32)
                        pin_w_f = _points_to_world_np(np.asarray(raw_f, dtype=np.float32), wm_f, np)
                        if use_proxy and proxy is not None:
                            pin_w_f = cp.recompute_proxy_positions(
                                pin_w_f, proxy["vert_to_cluster"], proxy["cluster_counts"], n_sim
                            )
                        wp_pin_target = wp.array(pin_w_f, dtype=wp.vec3, device=dev)

                same_col_topo = False
                cur_col_pts, cur_col_tris = prev_col_pts, prev_col_tris
                if col_animated:
                    cur_col_pts, cur_col_tris = _sample_collider_at_time(collider_prims, tc_f, skel_ctx)
                    same_col_topo = (
                        wp_col_mesh is not None
                        and cur_col_pts is not None
                        and prev_col_pts is not None
                        and cur_col_pts.shape == prev_col_pts.shape
                        and cur_col_tris is not None
                        and prev_col_tris is not None
                        and cur_col_tris.size == prev_col_tris.size
                    )
                    if same_col_topo:
                        wp_col_pts_a = wp.array(prev_col_pts, dtype=wp.vec3, device=dev)
                        wp_col_pts_b = wp.array(cur_col_pts, dtype=wp.vec3, device=dev)
                    elif cur_col_pts is not None and cur_col_tris is not None:
                        wp_col_pts = wp.array(cur_col_pts, dtype=wp.vec3, device=dev)
                        wp_col_tris = wp.array(cur_col_tris, dtype=int, device=dev)
                        wp_col_mesh = wp.Mesh(points=wp_col_pts, indices=wp_col_tris)
                        has_bound_pins = False

                for s_i in range(substeps):
                    if pose_transition:
                        wp.launch(
                            ck.cloth_lerp_collider_pts_kernel, dim=n_sim,
                            inputs=[wp_previous_skin, wp_next_skin, wp_pin_target, (s_i + 1.0) / substeps],
                            device=dev,
                        )
                    if same_col_topo:
                        alpha = float(s_i + 1) / float(substeps)
                        wp.launch(
                            ck.cloth_lerp_collider_pts_kernel,
                            dim=int(cur_col_pts.shape[0]),
                            inputs=[wp_col_pts_a, wp_col_pts_b, wp_col_pts, alpha],
                            device=dev,
                        )
                        wp_col_mesh.refit()
                    _run_substep(wp_col_mesh, dt_sub, inv_dt_sub, rebuild_hash=(s_i == 0))

                if pose_transition:
                    wp.copy(wp_previous_skin, wp_next_skin)
                prev_col_pts = cur_col_pts
                prev_col_tris = cur_col_tris

                xf_out = UsdGeom.XformCache(tc_f)
                inv_wm_f = np.asarray(xf_out.GetLocalToWorldTransform(prim).GetInverse(), dtype=np.float32)
                out_times.append(float(f))
                out_local_frames.append(_read_local_frame(inv_wm_f))
    else:
        # Lightweight CPU fallback when Warp is unavailable
        pos = sim_pos_start.copy()
        vel = np.zeros_like(pos)
        g_np = np.array(gravity_vec, dtype=np.float32)
        w_np = np.array(wind_vec, dtype=np.float32)
        e0, e1, erest = topo["edge_v0"], topo["edge_v1"], topo["edge_rest"]
        b0, b1, brest = topo["bend_v0"], topo["bend_v1"], topo["bend_rest"]
        pinned = sim_mask >= 0.999

        def _cpu_substep():
            nonlocal pos, vel
            prev = pos.copy()
            free = ~pinned
            vel[free] = vel[free] * max(0.0, 1.0 - damping) + (g_np + (w_np - vel[free]) * (air_drag * 0.25)) * dt_sub
            pos[free] = pos[free] + vel[free] * dt_sub
            for _ in range(iterations):
                for idx_a, idx_b, rest_l, st in ((e0, e1, erest, stretch_stiff), (b0, b1, brest, bend_stiff)):
                    if idx_a.size == 0 or st <= 0.0:
                        continue
                    diff = pos[idx_b] - pos[idx_a]
                    dist = np.linalg.norm(diff, axis=1)
                    valid = dist > 1.0e-7
                    if not np.any(valid):
                        continue
                    wa = inv_mass_np[idx_a[valid]]
                    wb = inv_mass_np[idx_b[valid]]
                    ws = wa + wb
                    ok = ws > 1.0e-8
                    if not np.any(ok):
                        continue
                    ia = idx_a[valid][ok]
                    ib = idx_b[valid][ok]
                    err = dist[valid][ok] - rest_l[valid][ok]
                    n = diff[valid][ok] / dist[valid][ok][:, None]
                    sc = (st * err / ws[ok])[:, None]
                    np.add.at(pos, ia, n * (sc * wa[ok][:, None] * 0.5))
                    np.add.at(pos, ib, -n * (sc * wb[ok][:, None] * 0.5))
            pos[pinned] = sim_pos_start[pinned]
            vel[free] = (pos[free] - prev[free]) * inv_dt_sub
            vel[pinned] = 0.0

        preroll = max(1, settle_steps) if sim_mode == "static" else settle_steps
        for _ in range(preroll):
            _cpu_substep()
        vel.fill(0.0)
        for idx_f, f in enumerate(frame_list):
            if idx_f > 0:
                for _ in range(substeps):
                    _cpu_substep()
            out_times.append(float(f))
            if use_proxy and proxy is not None:
                fine_p = cp.reconstruct_fine_from_proxy_cpu(
                    pos_world_start, mask_np, sim_pos_start, pos, proxy
                )
                out_local_frames.append(_points_to_world_np(fine_p, inv_world_start, np))
            else:
                out_local_frames.append(_points_to_world_np(pos, inv_world_start, np))

    _CLOTH_SIM_CACHE[cache_key] = (list(out_times), [arr.copy() for arr in out_local_frames])
    while len(_CLOTH_SIM_CACHE) > _MAX_CLOTH_SIM_CACHE:
        _CLOTH_SIM_CACHE.popitem(last=False)

    return out_times, out_local_frames


def _cloth_live_params_sig(cfg: dict, prim_path: str, n_verts: int, mask_np: np.ndarray, up_axis: str):
    return (
        prim_path,
        n_verts,
        hashlib.sha256(mask_np.tobytes()).hexdigest()[:16],
        str(cfg.get("simMode") or "animated"),
        int(cfg.get("clothSubsteps", 4) or 4),
        int(cfg.get("clothIterations", 8) or 8),
        round(float(cfg.get("clothStretchStiffness", 0.95)), 5),
        round(float(cfg.get("clothBendStiffness", 0.35)), 5),
        round(float(cfg.get("clothDamping", 0.08)), 5),
        round(float(cfg.get("clothSimScale", 1.0) or 1.0), 5),
        round(float(cfg.get("clothGravity", 9.81)), 5),
        round(float(cfg.get("clothCollisionMargin", 0.004)), 6),
        round(float(cfg.get("clothFriction", 0.35)), 5),
        round(float(cfg.get("simAirDrag", 0.05)), 5),
        tuple(round(float(v), 5) for v in (cfg.get("simWind") or (0.0, 0.0, 0.0))[:3]),
        bool(cfg.get("simSelfCollision", True)),
        round(float(cfg.get("simSelfThickness", 0.004)), 6),
        bool(cfg.get("simPinToCollider", True)),
        str(cfg.get("colliderQuery") or "__none__").strip(),
        int(cfg.get("simCacheVersion", 0) or 0),
        up_axis,
        str(cfg.get("clothSolver") or "style3d").strip().lower(),
        _cloth_proxy_target(cfg),
    )


def _build_cloth_step_runner(
    stage,
    prim,
    cfg: dict,
    start_f: int,
    initial_local_pts: np.ndarray | None = None,
    do_preroll: bool = False,
    status_label: str = "",
):
    """Initialize a persistent GPU (or CPU) cloth solver starting from `start_f`."""
    from pxr import Usd, UsdGeom

    mesh = UsdGeom.Mesh(prim)
    pts_attr = mesh.GetPointsAttr()
    if not pts_attr:
        return None
    prim_path = str(prim.GetPath())
    sim_scale = max(1.0e-3, min(10000.0, float(cfg.get("clothSimScale", 1.0) or 1.0)))
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y").upper()
    fps = max(1.0, float(cfg.get("simFps", stage.GetFramesPerSecond() or stage.GetTimeCodesPerSecond() or 24.0)))

    settle_steps = max(0, min(500, int(cfg.get("simSettleSteps", 12) or 0)))
    substeps = max(1, min(32, int(cfg.get("clothSubsteps", 4) or 4)))
    iterations = max(1, min(64, int(cfg.get("clothIterations", 8) or 8)))
    stretch_stiff = max(0.0, min(1.0, float(cfg.get("clothStretchStiffness", 0.95))))
    bend_stiff = max(0.0, min(1.0, float(cfg.get("clothBendStiffness", 0.35))))
    damping = max(0.0, min(0.95, float(cfg.get("clothDamping", 0.08))))
    friction = max(0.0, min(1.0, float(cfg.get("clothFriction", 0.35))))
    air_drag = max(0.0, min(5.0, float(cfg.get("simAirDrag", 0.05))))
    raw_wind = cfg.get("simWind")
    self_col = bool(cfg.get("simSelfCollision", True))
    pin_to_collider = bool(cfg.get("simPinToCollider", True))
    collider_query = str(cfg.get("colliderQuery") or "__none__").strip()
    cloth_solver = str(cfg.get("clothSolver") or "style3d").strip().lower()

    sample_times_in = list(pts_attr.GetTimeSamples())
    start_tc = Usd.TimeCode(float(start_f))
    if initial_local_pts is not None:
        start_local_np = np.ascontiguousarray(initial_local_pts, dtype=np.float32)
    else:
        raw_pts = pts_attr.Get(start_tc if sample_times_in else Usd.TimeCode.Default())
        if raw_pts is None or len(raw_pts) == 0:
            return None
        start_local_np = np.ascontiguousarray(raw_pts, dtype=np.float32)
    n_verts = int(start_local_np.shape[0])
    if n_verts == 0:
        return None

    xform_start = UsdGeom.XformCache(start_tc)
    _, tris = _triangulate_mesh(mesh, start_tc, xform_start, np)
    if tris is None or tris.size == 0:
        return None
    world_mat_start = np.asarray(xform_start.GetLocalToWorldTransform(prim), dtype=np.float32)
    inv_world_start = np.asarray(xform_start.GetLocalToWorldTransform(prim).GetInverse(), dtype=np.float32)
    pos_world_start = _points_to_world_np(start_local_np, world_mat_start, np)

    unit_scale = _effective_cloth_unit_scale(stage, world_mat_start, sim_scale)
    gravity_mag = float(cfg.get("clothGravity", 9.81)) * unit_scale
    margin = max(0.0, float(cfg.get("clothCollisionMargin", 0.004))) * unit_scale
    if isinstance(raw_wind, (list, tuple)) and len(raw_wind) >= 3:
        wind_vec = (float(raw_wind[0]) * unit_scale, float(raw_wind[1]) * unit_scale, float(raw_wind[2]) * unit_scale)
    else:
        wind_vec = (0.0, 0.0, 0.0)
    self_thick = max(0.0, float(cfg.get("simSelfThickness", 0.004))) * unit_scale
    gravity_vec = (0.0, 0.0, -gravity_mag) if up_axis == "Z" else (0.0, -gravity_mag, 0.0)

    mask_map = cfg.get("maskWeights") if isinstance(cfg.get("maskWeights"), dict) else {}
    mask_np = decode_mesh_mask(mask_map.get(prim_path), n_verts)
    params_sig = _cloth_live_params_sig(cfg, prim_path, n_verts, mask_np, up_axis)

    collider_prims = _collect_collider_prims(stage, collider_query, prim_path)
    skel_ctx = _build_skel_context(stage) if collider_prims else None
    col_animated = _collider_is_animated(collider_prims, skel_ctx)
    c_pts_start, c_tris_start = _sample_collider_at_time(collider_prims, start_tc, skel_ctx)

    import cloth_proxy as cp

    proxy_threshold = 120000 if cloth_solver == "style3d" else cp.PROXY_VERTEX_THRESHOLD
    use_proxy = n_verts > proxy_threshold
    seam_tol = 0.0025 * unit_scale
    proxy = None
    if use_proxy:
        proxy = _get_cloth_sim_proxy(prim_path, pos_world_start, tris, _cloth_proxy_target(cfg), status_label, seam_tol=seam_tol)
        n_sim = proxy["n_proxy"]
        sim_pos_start = proxy["proxy_pos"]
        sim_mask = cp.aggregate_proxy_mask(mask_np, proxy["vert_to_cluster"], n_sim)
        topo = proxy
    else:
        n_sim = n_verts
        sim_pos_start = pos_world_start
        sim_mask = mask_np
        topo = _extract_mesh_topology(pos_world_start, tris, seam_tol=seam_tol)

    inv_mass_np = np.clip(1.0 - sim_mask, 0.0, 1.0).astype(np.float32)
    inv_mass_np[sim_mask >= 0.999] = 0.0

    import cloth_kernels as ck

    wp, dev = ck.get_warp()
    dt_sub = (1.0 / fps) / float(substeps)
    inv_dt_sub = 1.0 / max(1.0e-6, dt_sub)
    median_edge = float(np.median(topo["edge_rest"])) if topo["edge_rest"].size > 0 else 0.01 * unit_scale
    max_step = min(0.05 * unit_scale, max(median_edge * 1.0, 0.005 * unit_scale))
    max_speed = 6.0 * unit_scale
    settle_max_speed = 2.5 * unit_scale
    max_query_dist = max(0.25 * unit_scale, margin * 12.0)
    proxy_margin = (margin + median_edge * 0.35) if use_proxy else margin

    if wp is not None and dev is not None:
        wp_pos = wp.array(sim_pos_start, dtype=wp.vec3, device=dev)
        wp_rest_pos = wp.array(sim_pos_start, dtype=wp.vec3, device=dev)
        wp_prev = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_vel = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_normals = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_pin_w = wp.array(sim_mask, dtype=float, device=dev)
        wp_pin_target = wp.array(sim_pos_start, dtype=wp.vec3, device=dev)
        wp_inv_mass = wp.array(inv_mass_np, dtype=float, device=dev)
        wp_local_out = wp.zeros(n_verts, dtype=wp.vec3, device=dev)
        wp_fine_start = wp.array(pos_world_start, dtype=wp.vec3, device=dev) if use_proxy else None
        wp_fine_out = wp.zeros(n_verts, dtype=wp.vec3, device=dev) if use_proxy else None
        wp_fine_mask = wp.array(mask_np, dtype=float, device=dev) if use_proxy else None
        wp_bind_idx = wp.array(proxy["bind_idx"], dtype=int, device=dev) if use_proxy else None
        wp_bind_w = wp.array(proxy["bind_w"], dtype=float, device=dev) if use_proxy else None
        wp_proxy_rot = wp.zeros(n_sim, dtype=wp.mat33, device=dev) if use_proxy else None
        wp_tris = wp.array(topo["tris"], dtype=int, device=dev)
        wp_e0 = wp.array(topo["edge_v0"], dtype=int, device=dev)
        wp_e1 = wp.array(topo["edge_v1"], dtype=int, device=dev)
        wp_erest = wp.array(topo["edge_rest"], dtype=float, device=dev)
        wp_b0 = wp.array(topo["bend_v0"], dtype=int, device=dev)
        wp_b1 = wp.array(topo["bend_v1"], dtype=int, device=dev)
        wp_brest = wp.array(topo["bend_rest"], dtype=float, device=dev)
        wp_adj_off = wp.array(topo["adj_offsets"], dtype=int, device=dev)
        wp_adj_nbr = wp.array(topo["adj_neighbors"], dtype=int, device=dev)
        wp_corr_sum = wp.zeros(n_sim, dtype=wp.vec3, device=dev)
        wp_corr_cnt = wp.zeros(n_sim, dtype=int, device=dev)

        n_tris = int(topo["tris"].size // 3)
        n_edges = int(topo["edge_v0"].size)
        n_bends = int(topo["bend_v0"].size)
        g_vec = wp.vec3(*gravity_vec)
        w_vec = wp.vec3(*wind_vec)

        tether_anchors_np, tether_dists_np = _compute_lra_tethers(sim_pos_start, topo, sim_mask)
        has_lra = bool(np.any(tether_anchors_np >= 0))
        wp_tether_anchor = wp.array(tether_anchors_np, dtype=int, device=dev) if has_lra else None
        wp_tether_dist = wp.array(tether_dists_np, dtype=float, device=dev) if has_lra else None
        lra_allowance = max(0.005, (1.0 - stretch_stiff) * 0.15 + 0.01)
        sim_stretch_iters = (
            max(20, min(64, int(round((iterations * 8) * (4.0 / max(1, substeps))))))
            if stretch_stiff > 0.0
            else 0
        )
        sim_bend_iters = max(1, min(4, iterations // 3)) if bend_stiff > 0.0 else 0

        global _LAST_CLOTH_SOLVER_INFO
        newton_solver = None
        if cloth_solver in ("style3d", "newton"):
            try:
                import cloth_newton as cn

                if cloth_solver == "style3d":
                    panel_verts, panel_indices = (None, None)
                    if not use_proxy:
                        orient = mesh.GetOrientationAttr().Get(start_tc)
                        panel_verts, panel_indices = cn.extract_usd_uv_panels(
                            mesh,
                            pos_world_start,
                            start_tc,
                            flip_winding=(orient == UsdGeom.Tokens.leftHanded),
                        )
                    newton_solver = cn.NewtonStyle3DClothSolver(
                        sim_pos_start,
                        topo["tris"],
                        panel_verts=panel_verts,
                        panel_indices=panel_indices,
                        stretch_stiff=stretch_stiff,
                        bend_stiff=bend_stiff,
                        damping=damping,
                        air_drag=air_drag,
                        unit_scale=unit_scale,
                        up_axis=up_axis,
                        gravity_vec=gravity_vec,
                        iterations=iterations,
                        self_collision=self_col,
                        self_thickness=self_thick,
                    )
                    uv_tag = "UV" if newton_solver.using_uv_panels else "3D"
                    _LAST_CLOTH_SOLVER_INFO = f"Style3D ({uv_tag}, {n_sim:,}v{' proxy' if use_proxy else ''})"
                else:
                    newton_solver = cn.NewtonClothSolver(
                        sim_pos_start,
                        topo["tris"],
                        stretch_stiff=stretch_stiff,
                        bend_stiff=bend_stiff,
                        damping=damping,
                        air_drag=air_drag,
                        unit_scale=unit_scale,
                        up_axis=up_axis,
                        gravity_vec=gravity_vec,
                        iterations=iterations,
                        self_collision=self_col,
                        self_thickness=self_thick,
                    )
                    _LAST_CLOTH_SOLVER_INFO = f"Newton VBD ({n_sim:,}v{' proxy' if use_proxy else ''})"
                newton_solver.sync_mask_from_inv_mass(wp_inv_mass)
            except Exception as _ns_err:
                sys.stderr.write(f"[ClothSim] {cloth_solver} init failed ({_ns_err}), falling back\n")
                newton_solver = None
                _LAST_CLOTH_SOLVER_INFO = f"XPBD fallback ({n_sim:,}v)"
        else:
            _LAST_CLOTH_SOLVER_INFO = f"Warp XPBD ({n_sim:,}v{' proxy' if use_proxy else ''})"

        hash_grid = (
            wp.HashGrid(dim_x=64, dim_y=64, dim_z=64, device=dev)
            if (newton_solver is None and self_col and self_thick > 1.0e-6)
            else None
        )

        state = {
            "wp_col_pts": None,
            "wp_col_tris": None,
            "wp_col_mesh": None,
            "wp_col_pts_a": None,
            "wp_col_pts_b": None,
            "has_bound_pins": False,
            "prev_col_pts": c_pts_start,
            "prev_col_tris": c_tris_start,
            "wp_pin_target": wp_pin_target,
        }
        wp_pin_face = wp.full(n_sim, -1, dtype=int, device=dev)
        wp_pin_uv = wp.zeros(n_sim, dtype=wp.vec2, device=dev)
        wp_pin_offset = wp.zeros(n_sim, dtype=float, device=dev)

        if c_pts_start is not None and c_tris_start is not None:
            state["wp_col_pts"] = wp.array(c_pts_start, dtype=wp.vec3, device=dev)
            state["wp_col_tris"] = wp.array(c_tris_start, dtype=int, device=dev)
            state["wp_col_mesh"] = wp.Mesh(points=state["wp_col_pts"], indices=state["wp_col_tris"])
            state["wp_col_pts_a"] = wp.array(c_pts_start, dtype=wp.vec3, device=dev)
            state["wp_col_pts_b"] = wp.array(c_pts_start, dtype=wp.vec3, device=dev)
            if pin_to_collider and float(sim_mask.max()) > 1.0e-4:
                wp.launch(
                    ck.cloth_bind_collider_pins_kernel,
                    dim=n_sim,
                    inputs=[
                        wp_pos,
                        wp_pin_w,
                        state["wp_col_mesh"].id,
                        margin,
                        max_query_dist,
                        wp_pin_face,
                        wp_pin_uv,
                        wp_pin_offset,
                    ],
                    device=dev,
                )
                state["has_bound_pins"] = True

        fine_inv_mass_np = np.clip(1.0 - mask_np, 0.0, 1.0).astype(np.float32) if use_proxy else None
        if fine_inv_mass_np is not None:
            fine_inv_mass_np[mask_np >= 0.999] = 0.0
        wp_fine_inv_mass = wp.array(fine_inv_mass_np, dtype=float, device=dev) if fine_inv_mass_np is not None else None

        def _run_substep(col_mesh_ref, step_dt, step_inv_dt, step_damping=damping, step_max_speed=max_speed, rebuild_hash=True, is_settle=False):
            if col_mesh_ref is not None and state["has_bound_pins"]:
                wp.launch(
                    ck.cloth_eval_collider_pins_kernel,
                    dim=n_sim,
                    inputs=[wp_pin_w, wp_pin_face, wp_pin_uv, wp_pin_offset, col_mesh_ref.id, state["wp_pin_target"]],
                    device=dev,
                )
            wp_normals.zero_()
            if n_tris > 0:
                wp.launch(ck.accum_face_normals_kernel, dim=n_tris, inputs=[wp_pos, wp_tris, wp_normals], device=dev)
            wp.launch(ck.normalize_normals_kernel, dim=n_sim, inputs=[wp_normals], device=dev)
            if newton_solver is not None:
                newton_solver.step_sim(
                    step_dt,
                    wp_pin_w=wp_pin_w,
                    wp_pin_target=state["wp_pin_target"],
                    wp_inv_mass=wp_inv_mass,
                    wp_normals=wp_normals,
                    wind_vec=wind_vec,
                    air_drag=air_drag,
                    damping=step_damping,
                    max_speed=step_max_speed,
                    collider_mesh_id=col_mesh_ref.id if col_mesh_ref is not None else None,
                    margin=proxy_margin,
                    friction=friction,
                    max_query_dist=max_query_dist,
                    is_settle=is_settle,
                    wp_e0=wp_e0 if n_edges > 0 else None,
                    wp_e1=wp_e1 if n_edges > 0 else None,
                    wp_erest=wp_erest if n_edges > 0 else None,
                    wp_corr_sum=wp_corr_sum,
                    wp_corr_cnt=wp_corr_cnt,
                    wp_tether_anchor=wp_tether_anchor if has_lra else None,
                    wp_tether_dist=wp_tether_dist if has_lra else None,
                    max_step=max_step,
                    stretch_stiff=stretch_stiff,
                )
                wp.copy(wp_pos, newton_solver.get_positions_wp())
                return
            wp.launch(
                ck.cloth_sim_predict_kernel,
                dim=n_sim,
                inputs=[
                    wp_pos, wp_prev, wp_vel, wp_normals, wp_pin_w, state["wp_pin_target"],
                    g_vec, w_vec, air_drag, step_dt, step_damping, step_max_speed,
                ],
                device=dev,
            )
            wp_corr_sum.zero_()
            wp_corr_cnt.zero_()
            if sim_stretch_iters > 0 and n_edges > 0:
                mid_col_it = sim_stretch_iters // 2
                for it_s in range(sim_stretch_iters):
                    wp.launch(
                        ck.cloth_stretch_jacobi_kernel,
                        dim=n_edges,
                        inputs=[wp_pos, wp_inv_mass, wp_e0, wp_e1, wp_erest, wp_corr_sum, wp_corr_cnt, stretch_stiff],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=n_sim,
                        inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 1.65, max_step],
                        device=dev,
                    )
                    if it_s == mid_col_it and col_mesh_ref is not None:
                        wp.launch(
                            ck.cloth_collider_kernel,
                            dim=n_sim,
                            inputs=[wp_pos, wp_prev, wp_inv_mass, col_mesh_ref.id, proxy_margin, 0.0, max_query_dist],
                            device=dev,
                        )
            if sim_bend_iters > 0 and n_bends > 0:
                for _ in range(sim_bend_iters):
                    wp.launch(
                        ck.cloth_bend_jacobi_kernel,
                        dim=n_bends,
                        inputs=[wp_pos, wp_inv_mass, wp_b0, wp_b1, wp_brest, wp_corr_sum, wp_corr_cnt, bend_stiff],
                        device=dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=n_sim,
                        inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 0.85, max_step],
                        device=dev,
                    )
            if has_lra and wp_tether_anchor is not None and wp_tether_dist is not None:
                wp.launch(
                    ck.cloth_lra_tether_kernel,
                    dim=n_sim,
                    inputs=[wp_pos, wp_inv_mass, wp_tether_anchor, wp_tether_dist, lra_allowance],
                    device=dev,
                )
            if col_mesh_ref is not None:
                wp.launch(
                    ck.cloth_collider_kernel,
                    dim=n_sim,
                    inputs=[wp_pos, wp_prev, wp_inv_mass, col_mesh_ref.id, proxy_margin, friction, max_query_dist],
                    device=dev,
                )
            if hash_grid is not None and self_thick > 1.0e-6:
                if rebuild_hash:
                    hash_grid.build(points=wp_pos, radius=max(self_thick * 1.5, 1.0e-4))
                wp.launch(
                    ck.cloth_self_collision_kernel,
                    dim=n_sim,
                    inputs=[
                        hash_grid.id,
                        wp_pos,
                        wp_rest_pos,
                        wp_inv_mass,
                        wp_adj_off,
                        wp_adj_nbr,
                        wp_corr_sum,
                        wp_corr_cnt,
                        self_thick,
                    ],
                    device=dev,
                )
                wp.launch(
                    ck.cloth_apply_jacobi_kernel,
                    dim=n_sim,
                    inputs=[wp_pos, wp_corr_sum, wp_corr_cnt, 0.9, max_step],
                    device=dev,
                )
                if col_mesh_ref is not None:
                    wp.launch(
                        ck.cloth_collider_kernel,
                        dim=n_sim,
                        inputs=[wp_pos, wp_prev, wp_inv_mass, col_mesh_ref.id, proxy_margin, 0.0, max_query_dist],
                        device=dev,
                    )
            wp.launch(
                ck.cloth_sim_update_vel_kernel,
                dim=n_sim,
                inputs=[wp_pos, wp_prev, wp_vel, wp_inv_mass, step_inv_dt, step_damping * 0.25, step_max_speed],
                device=dev,
            )

        def _read_local_frame(inv_mat_np):
            src_world = wp_pos
            if use_proxy and wp_fine_start is not None and wp_fine_out is not None:
                wp.launch(
                    ck.cloth_compute_proxy_rotations_kernel,
                    dim=n_sim,
                    inputs=[wp_rest_pos, wp_pos, wp_adj_off, wp_adj_nbr, wp_proxy_rot],
                    device=dev,
                )
                wp.launch(
                    ck.cloth_reconstruct_fine_kernel,
                    dim=n_verts,
                    inputs=[
                        wp_fine_start,
                        wp_fine_out,
                        wp_fine_mask,
                        wp_rest_pos,
                        wp_pos,
                        wp_proxy_rot,
                        wp_bind_idx,
                        wp_bind_w,
                    ],
                    device=dev,
                )
                if state["wp_col_mesh"] is not None and wp_fine_inv_mass is not None:
                    fine_query = min(max_query_dist, margin) if cloth_solver == "style3d" and newton_solver is not None else max_query_dist
                    wp.launch(
                        ck.cloth_collider_kernel,
                        dim=n_verts,
                        inputs=[wp_fine_out, wp_fine_out, wp_fine_inv_mass, state["wp_col_mesh"].id, margin, 0.0, fine_query],
                        device=dev,
                    )
                src_world = wp_fine_out
            m0 = wp.vec3(float(inv_mat_np[0, 0]), float(inv_mat_np[0, 1]), float(inv_mat_np[0, 2]))
            m1 = wp.vec3(float(inv_mat_np[1, 0]), float(inv_mat_np[1, 1]), float(inv_mat_np[1, 2]))
            m2 = wp.vec3(float(inv_mat_np[2, 0]), float(inv_mat_np[2, 1]), float(inv_mat_np[2, 2]))
            t = wp.vec3(float(inv_mat_np[3, 0]), float(inv_mat_np[3, 1]), float(inv_mat_np[3, 2]))
            wp.launch(ck.world_to_local_kernel, dim=n_verts, inputs=[src_world, wp_local_out, m0, m1, m2, t], device=dev)
            return np.ascontiguousarray(wp_local_out.numpy(), dtype=np.float32)

        if do_preroll and settle_steps > 0:
            settle_damp = max(damping, 0.35)
            for p_i in range(settle_steps):
                _run_substep(state["wp_col_mesh"], dt_sub, inv_dt_sub, settle_damp, settle_max_speed, rebuild_hash=(p_i % 2 == 0), is_settle=True)
            wp_vel.zero_()
            if newton_solver is not None:
                newton_solver.state_0.particle_qd.zero_()

        initial_out = _read_local_frame(inv_world_start)

        def _step_to(next_f: int, cur_stage) -> np.ndarray:
            tc_f = Usd.TimeCode(float(next_f))
            cur_prim = cur_stage.GetPrimAtPath(prim_path)
            if cur_prim and cur_prim.IsValid():
                cur_pts_attr = UsdGeom.Mesh(cur_prim).GetPointsAttr()
                if not state["has_bound_pins"] and sample_times_in and float(sim_mask.max()) > 1.0e-4 and cur_pts_attr:
                    raw_f = cur_pts_attr.Get(tc_f)
                    if raw_f is not None and len(raw_f) == n_verts:
                        xf_f = UsdGeom.XformCache(tc_f)
                        wm_f = np.asarray(xf_f.GetLocalToWorldTransform(cur_prim), dtype=np.float32)
                        pin_w_f = _points_to_world_np(np.asarray(raw_f, dtype=np.float32), wm_f, np)
                        if use_proxy and proxy is not None:
                            pin_w_f = cp.recompute_proxy_positions(
                                pin_w_f, proxy["vert_to_cluster"], proxy["cluster_counts"], n_sim
                            )
                        state["wp_pin_target"] = wp.array(pin_w_f, dtype=wp.vec3, device=dev)

            col_stage_id = id(cur_stage)
            if state.get("col_stage_id") != col_stage_id:
                state["col_stage_id"] = col_stage_id
                state["col_prims"] = _collect_collider_prims(cur_stage, collider_query, prim_path) if collider_query and collider_query != "__none__" else []
                state["col_skel"] = _build_skel_context(cur_stage) if state["col_prims"] else None
            cur_colliders = state["col_prims"]
            cur_skel = state["col_skel"]
            same_col_topo = False
            cur_col_pts, cur_col_tris = state["prev_col_pts"], state["prev_col_tris"]
            if col_animated and cur_colliders:
                cur_col_pts, cur_col_tris = _sample_collider_at_time(cur_colliders, tc_f, cur_skel)
                same_col_topo = (
                    state["wp_col_mesh"] is not None
                    and cur_col_pts is not None
                    and state["prev_col_pts"] is not None
                    and cur_col_pts.shape == state["prev_col_pts"].shape
                    and cur_col_tris is not None
                    and state["prev_col_tris"] is not None
                    and cur_col_tris.size == state["prev_col_tris"].size
                )
                if same_col_topo:
                    n_c = int(cur_col_pts.shape[0])
                    if state.get("wp_col_pts_a") is None or state["wp_col_pts_a"].shape[0] != n_c:
                        state["wp_col_pts_a"] = wp.array(state["prev_col_pts"], dtype=wp.vec3, device=dev)
                        state["wp_col_pts_b"] = wp.array(cur_col_pts, dtype=wp.vec3, device=dev)
                    else:
                        # Swap previous B into A on GPU (zero H2D copy for A!) and upload only B
                        state["wp_col_pts_a"], state["wp_col_pts_b"] = state["wp_col_pts_b"], state["wp_col_pts_a"]
                        wp.copy(state["wp_col_pts_b"], wp.array(cur_col_pts, dtype=wp.vec3, device="cpu"))
                elif cur_col_pts is not None and cur_col_tris is not None:
                    state["wp_col_pts"] = wp.array(cur_col_pts, dtype=wp.vec3, device=dev)
                    state["wp_col_tris"] = wp.array(cur_col_tris, dtype=int, device=dev)
                    state["wp_col_mesh"] = wp.Mesh(points=state["wp_col_pts"], indices=state["wp_col_tris"])
                    state["wp_col_pts_a"] = None
                    state["wp_col_pts_b"] = None
                    state["has_bound_pins"] = False

            for s_i in range(substeps):
                if same_col_topo:
                    alpha = float(s_i + 1) / float(substeps)
                    wp.launch(
                        ck.cloth_lerp_collider_pts_kernel,
                        dim=int(cur_col_pts.shape[0]),
                        inputs=[state["wp_col_pts_a"], state["wp_col_pts_b"], state["wp_col_pts"], alpha],
                        device=dev,
                    )
                    state["wp_col_mesh"].refit()
                _run_substep(state["wp_col_mesh"], dt_sub, inv_dt_sub, rebuild_hash=(s_i == 0))

            state["prev_col_pts"] = cur_col_pts
            state["prev_col_tris"] = cur_col_tris
            xf_out = UsdGeom.XformCache(tc_f)
            inv_wm_f = np.asarray(
                xf_out.GetLocalToWorldTransform(cur_prim if (cur_prim and cur_prim.IsValid()) else prim).GetInverse(),
                dtype=np.float32,
            )
            return _read_local_frame(inv_wm_f)

        pull_state = {
            "active": False,
            "drag_id": -1,
            "depth": 0.0,
            "tri_idx": -1,
            "bary": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            "wp_pull_w": None,
            "wp_pull_off": None,
        }

        def _step_live(mouse_pull: dict | None = None, cam_basis: dict | None = None) -> np.ndarray:
            pull_active = bool(isinstance(mouse_pull, dict) and mouse_pull.get("active") and isinstance(cam_basis, dict))
            target_world = None
            pull_str = 0.75
            # Use broad-radius hand pull (`apply_mouse_pull`) for ALL solvers including Style3D:
            # Style3D's single-triangle `set_mouse_drag` only pulls 3 vertices out of ~96k,
            # creating a tiny elastic cone that snaps right back on release.
            use_implicit_drag = False
            ray_tris = getattr(newton_solver, "clean_tris", None)
            if ray_tris is None:
                ray_tris = topo["tris"]
            if pull_active:
                nx_p = float(mouse_pull.get("nx", 0.5))
                ny_p = float(mouse_pull.get("ny", 0.5))
                pull_str = max(0.1, min(2.0, float(mouse_pull.get("strength", 0.75))))
                drag_id = int(mouse_pull.get("dragId", 0) or 0)
                origin, ray_dir = _ray_from_screen(nx_p, ny_p, cam_basis)
                is_new_grab = (
                    bool(mouse_pull.get("newDrag"))
                    or (drag_id != 0 and drag_id != pull_state["drag_id"])
                    or (not pull_state["active"])
                )
                if is_new_grab:
                    pull_state["drag_id"] = drag_id
                    cur_pts = wp_pos.numpy()
                    hit_pos, _hit_dist, _hit_n, hit_tri = _raycast_mesh_triangles_with_face(origin, ray_dir, cur_pts, ray_tris)
                    if hit_pos is not None:
                        depth = float(np.dot(hit_pos - origin, ray_dir))
                        pull_state["active"] = True
                        pull_state["depth"] = depth
                        pull_state["tri_idx"] = int(hit_tri) if hit_tri is not None else -1
                        if hit_tri is not None and int(hit_tri) >= 0 and (int(hit_tri) * 3 + 2) < ray_tris.size:
                            i0 = int(ray_tris[int(hit_tri) * 3 + 0])
                            i1 = int(ray_tris[int(hit_tri) * 3 + 1])
                            i2 = int(ray_tris[int(hit_tri) * 3 + 2])
                            v0, v1, v2 = cur_pts[i0], cur_pts[i1], cur_pts[i2]
                            e0, e1, ep = v1 - v0, v2 - v0, hit_pos - v0
                            d00 = float(np.dot(e0, e0))
                            d01 = float(np.dot(e0, e1))
                            d11 = float(np.dot(e1, e1))
                            d20 = float(np.dot(ep, e0))
                            d21 = float(np.dot(ep, e1))
                            denom = d00 * d11 - d01 * d01
                            if abs(denom) > 1.0e-12:
                                bv = max(0.0, min(1.0, (d11 * d20 - d01 * d21) / denom))
                                bw = max(0.0, min(1.0, (d00 * d21 - d01 * d20) / denom))
                                bu = max(0.0, 1.0 - bv - bw)
                                s_b = bu + bv + bw
                                pull_state["bary"] = (bu / s_b, bv / s_b, bw / s_b) if s_b > 1e-8 else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                            else:
                                pull_state["bary"] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                        if not use_implicit_drag:
                            grab_r = max(0.03 * unit_scale, float(mouse_pull.get("radius", 0.08)) * unit_scale * 0.55)
                            dists = np.linalg.norm(cur_pts - hit_pos[None, :], axis=1)
                            t = np.clip(dists / max(1.0e-5, grab_r), 0.0, 1.0)
                            pw = ((1.0 - t * t) ** 2).astype(np.float32)
                            pw[dists >= grab_r] = 0.0
                            if float(pw.max()) <= 1.0e-4:
                                pw[int(np.argmin(dists))] = 1.0
                            pw *= (inv_mass_np > 0.0).astype(np.float32)
                            poff = np.ascontiguousarray(cur_pts - hit_pos[None, :], dtype=np.float32)
                            pull_state["wp_pull_w"] = wp.array(pw, dtype=float, device=dev)
                            pull_state["wp_pull_off"] = wp.array(poff, dtype=wp.vec3, device=dev)
                    else:
                        pull_state["active"] = False
                        pull_state["tri_idx"] = -1
                if pull_state["active"]:
                    tw = origin + ray_dir * pull_state["depth"]
                    target_world = (float(tw[0]), float(tw[1]), float(tw[2]))
                    if (
                        state["wp_col_mesh"] is not None
                        and newton_solver is not None
                        and hasattr(newton_solver, "clamp_drag_target_outside_collider")
                    ):
                        target_world = newton_solver.clamp_drag_target_outside_collider(
                            target_world,
                            state["wp_col_mesh"].id,
                            proxy_margin,
                            max_query_dist,
                        )
            else:
                pull_state["active"] = False
                pull_state["tri_idx"] = -1

            if use_implicit_drag:
                if target_world is not None and pull_state["tri_idx"] >= 0:
                    newton_solver.set_mouse_drag(pull_state["tri_idx"], target_world, pull_state["bary"], pull_str)
                else:
                    newton_solver.set_mouse_drag(-1, None)

            for s_i in range(substeps):
                if (not use_implicit_drag) and target_world is not None and pull_state["wp_pull_w"] is not None:
                    if newton_solver is not None:
                        newton_solver.apply_mouse_pull(
                            pull_state["wp_pull_w"],
                            pull_state["wp_pull_off"],
                            target_world,
                            pull_str,
                            dt_sub,
                        )
                _run_substep(state["wp_col_mesh"], dt_sub, inv_dt_sub, rebuild_hash=(s_i == 0))
            return _read_local_frame(inv_world_start)

        return {
            "last_frame": int(start_f),
            "params_sig": params_sig,
            "n_verts": int(n_verts),
            "step_to": _step_to,
            "step_live": _step_live,
            "initial_points": initial_out,
        }

    # Lightweight CPU fallback runner
    pos = sim_pos_start.copy()
    vel = np.zeros_like(pos)
    g_np = np.array(gravity_vec, dtype=np.float32)
    w_np = np.array(wind_vec, dtype=np.float32)
    e0, e1, erest = topo["edge_v0"], topo["edge_v1"], topo["edge_rest"]
    b0, b1, brest = topo["bend_v0"], topo["bend_v1"], topo["bend_rest"]
    pinned = sim_mask >= 0.999

    def _cpu_substep():
        prev = pos.copy()
        free = ~pinned
        vel[free] = vel[free] * max(0.0, 1.0 - damping) + (g_np + (w_np - vel[free]) * (air_drag * 0.25)) * dt_sub
        pos[free] = pos[free] + vel[free] * dt_sub
        for _ in range(iterations):
            for idx_a, idx_b, rest_l, st in ((e0, e1, erest, stretch_stiff), (b0, b1, brest, bend_stiff)):
                if idx_a.size == 0 or st <= 0.0:
                    continue
                diff = pos[idx_b] - pos[idx_a]
                dist = np.linalg.norm(diff, axis=1)
                valid = dist > 1.0e-7
                if not np.any(valid):
                    continue
                wa = inv_mass_np[idx_a[valid]]
                wb = inv_mass_np[idx_b[valid]]
                ws = wa + wb
                ok = ws > 1.0e-8
                if not np.any(ok):
                    continue
                ia = idx_a[valid][ok]
                ib = idx_b[valid][ok]
                err = dist[valid][ok] - rest_l[valid][ok]
                n = diff[valid][ok] / dist[valid][ok][:, None]
                sc = (st * err / ws[ok])[:, None]
                np.add.at(pos, ia, n * (sc * wa[ok][:, None] * 0.5))
                np.add.at(pos, ib, -n * (sc * wb[ok][:, None] * 0.5))
        pos[pinned] = sim_pos_start[pinned]
        vel[free] = (pos[free] - prev[free]) * inv_dt_sub
        vel[pinned] = 0.0

    def _cpu_read_local(inv_mat_np):
        if use_proxy and proxy is not None:
            fine_p = cp.reconstruct_fine_from_proxy_cpu(
                pos_world_start, mask_np, sim_pos_start, pos, proxy
            )
            return _points_to_world_np(fine_p, inv_mat_np, np)
        return _points_to_world_np(pos, inv_mat_np, np)

    if do_preroll and settle_steps > 0:
        for _ in range(settle_steps):
            _cpu_substep()
        vel.fill(0.0)
    initial_out = _cpu_read_local(inv_world_start)

    def _cpu_step_to(next_f: int, _cur_stage) -> np.ndarray:
        for _ in range(substeps):
            _cpu_substep()
        return _cpu_read_local(inv_world_start)

    return {
        "last_frame": int(start_f),
        "params_sig": params_sig,
        "step_to": _cpu_step_to,
        "initial_points": initial_out,
    }


def _find_or_create_cache_overlay(stage):
    return stage.GetSessionLayer()


_CLOTH_SKIN_BAKED = "sublayer:clothSkinBaked"


def _skinned_cloth_local_points(mesh, binding, tc):
    from pxr import UsdGeom

    points = mesh.GetPointsAttr().Get(tc)
    if not points:
        return None
    skinned = _compute_skinned_points(binding, points, tc)
    if skinned is None:
        return None
    xforms = UsdGeom.XformCache(tc)
    mesh_world = xforms.GetLocalToWorldTransform(mesh.GetPrim())
    if abs(mesh_world.GetDeterminant()) < 1e-18:
        return None
    to_mesh = np.asarray(
        xforms.GetLocalToWorldTransform(binding[1].GetPrim()) * mesh_world.GetInverse()
    )
    return np.ascontiguousarray(_points_to_world_np(skinned, to_mesh, np), dtype=np.float32)


def _require_skinned_cloth_points(mesh, binding, time_code):
    points = _skinned_cloth_local_points(mesh, binding, time_code)
    if points is None:
        raise ValueError(f"Cannot evaluate skinned cloth at frame {time_code.GetValue():g}: {mesh.GetPath()}")
    return points


def _set_cloth_skin_baked(prim):
    from pxr import UsdSkel

    UsdSkel.BindingAPI.Apply(prim).CreateSkeletonRel().SetTargets([])
    prim.SetCustomDataByKey(_CLOTH_SKIN_BAKED, True)


def _bake_cloth_before_start(stage, mesh, binding, start_frame, entry):
    """Keep the upstream dress motion before the first simulated sample."""
    from pxr import Usd, Vt

    pts_attr = mesh.GetPointsAttr()
    first = math.ceil(stage.GetStartTimeCode())
    last = start_frame - 1
    if stage.HasAuthoredTimeCodeRange():
        last = min(last, math.ceil(stage.GetEndTimeCode()))
    prefix = {}
    tail = (start_frame - 1,) if first <= last < start_frame - 1 else ()
    for frame in chain(range(first, last + 1), tail):
        points = _skinned_cloth_local_points(mesh, binding, Usd.TimeCode(frame))
        if points is not None:
            prefix[frame] = points
    for frame, points in prefix.items():
        pts_attr.Set(Vt.Vec3fArray.FromNumpy(points), frame)
    entry["skin_prefix"] = prefix
    _set_cloth_skin_baked(mesh.GetPrim())


def step_cloth_simulation(
    stage,
    cfg: dict | None,
    target_frame: int,
    origin_frame: int | None = None,
    reset: bool = False,
    session_id: int | None = None,
) -> list[tuple[str, np.ndarray]]:
    """Advance (or initialize) interactive GPU cloth simulation to `target_frame`.

    Caches each simulated frame in `_CLOTH_LIVE_CACHE` and authors `points` at `target_frame`
    into the stage's SessionLayer so playback (`Play`) reads cached frames without re-simulating.
    Starting a new simulation session at `origin_frame` replaces the cache from `origin_frame`
    onwards (clearing any stale cached frames > `origin_frame` while preserving frames < `origin_frame`).
    """
    from pxr import Sdf, Usd, UsdGeom, Vt

    if not isinstance(cfg, dict) or stage is None:
        return []
    target_query = str(cfg.get("targetQuery") or "")
    col_q = str(cfg.get("colliderQuery") or "__none__").strip()
    cache_ver = (int(cfg.get("simCacheVersion", 0) or 0), _cloth_proxy_target(cfg))
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y").upper()
    sim_start_cfg = int(round(float(cfg.get("simStartFrame", 0) or 0)))

    overlay = _find_or_create_cache_overlay(stage)
    root_layer = stage.GetRootLayer()
    updates: list[tuple[str, np.ndarray]] = []
    f_int = int(round(float(target_frame)))
    orig_int = int(round(float(origin_frame))) if origin_frame is not None else f_int

    with Usd.EditContext(stage, overlay):
        target_prims = _collect_target_meshes(stage, target_query, make_editable=True)
        sim_prims = [
            p
            for p in target_prims
            if not (col_q and col_q != "__none__" and _mesh_query_matches(str(p.GetPath()), col_q))
        ]
        if not sim_prims:
            return []

        skel_ctx = None
        for prim in sim_prims:
            prim_path = str(prim.GetPath())
            mesh = UsdGeom.Mesh(prim)
            pts_attr = mesh.GetPointsAttr()
            if not pts_attr:
                continue

            runner = _CLOTH_LIVE_RUNNERS.get(prim_path)
            cache_entry = _CLOTH_LIVE_CACHE.get(prim_path)
            if cache_entry is None or cache_entry.get("version") != cache_ver:
                cache_entry = {"version": cache_ver, "frames": {}}
                _CLOTH_LIVE_CACHE[prim_path] = cache_entry
                runner = None

            # Determine vertex count & current mask for parameter signature check
            # (avoid copying 200k+ USD vertices on every step when a live runner is already active)
            if runner is not None and not reset and runner.get("last_frame") == f_int - 1 and runner.get("n_verts"):
                n_verts = int(runner["n_verts"])
            else:
                sample_times_in = list(pts_attr.GetTimeSamples())
                raw_cur = pts_attr.Get(Usd.TimeCode(float(f_int)) if sample_times_in else Usd.TimeCode.Default())
                if raw_cur is None or len(raw_cur) == 0:
                    continue
                n_verts = len(raw_cur)
            mask_map = cfg.get("maskWeights") if isinstance(cfg.get("maskWeights"), dict) else {}
            mask_np = decode_mesh_mask(mask_map.get(prim_path), n_verts)
            params_sig = _cloth_live_params_sig(cfg, prim_path, n_verts, mask_np, up_axis)

            is_new_session_start = (
                session_id is not None
                and f_int == orig_int
                and (runner is None or runner.get("session_id") != session_id or runner.get("stage") != stage)
            )
            can_continue = (
                not reset
                and not is_new_session_start
                and runner is not None
                and runner["params_sig"] == params_sig
                and runner["last_frame"] == f_int - 1
            )

            if can_continue:
                local_pts = runner["step_to"](f_int, stage)
                runner["last_frame"] = f_int
            else:
                binding = None
                initial_points = None
                if not prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED):
                    if skel_ctx is None:
                        skel_ctx = _build_skel_context(stage)
                    binding = skel_ctx.get(prim_path)
                    if binding is not None:
                        initial_points = _require_skinned_cloth_points(mesh, binding, Usd.TimeCode(f_int))
                live = _CLOTH_LIVE_PHYSICS_RUNNERS.get(prim_path)
                if live and live.get("stage") == stage and live.get("frame") == f_int:
                    initial_points = live.get("latest_points", initial_points)

                do_preroll = (f_int == orig_int) and (f_int <= sim_start_cfg) and (f_int not in cache_entry["frames"])
                runner = _build_cloth_step_runner(
                    stage,
                    prim,
                    cfg,
                    start_f=f_int,
                    initial_local_pts=initial_points,
                    do_preroll=do_preroll and initial_points is None and "skin_prefix" not in cache_entry,
                    status_label=f"[{prim.GetName()}]",
                )
                if runner is None:
                    continue
                # Seed from the displayed shape before replacing subsequent samples.
                for stale_f in [frame for frame in cache_entry["frames"] if frame > f_int]:
                    del cache_entry["frames"][stale_f]
                for stale_t in pts_attr.GetTimeSamples():
                    if stale_t > f_int + 1.0e-4:
                        pts_attr.ClearAtTime(stale_t)
                if binding is not None:
                    _bake_cloth_before_start(stage, mesh, binding, f_int, cache_entry)
                if "skin_prefix" in cache_entry:
                    cache_entry["skin_prefix"] = {
                        frame: points for frame, points in cache_entry["skin_prefix"].items() if frame < f_int
                    }
                if live and live.get("stage") == stage:
                    _CLOTH_LIVE_PHYSICS_RUNNERS.pop(prim_path, None)
                runner["session_id"] = session_id
                runner["stage"] = stage
                _CLOTH_LIVE_RUNNERS[prim_path] = runner
                local_pts = runner["initial_points"]

            cache_entry["frames"][f_int] = local_pts.copy()
            pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local_pts, dtype=np.float32)), float(f_int))
            if not stage.HasAuthoredTimeCodeRange():
                root_layer.startTimeCode = float(f_int)
                root_layer.endTimeCode = float(f_int)
            else:
                if float(f_int) < stage.GetStartTimeCode():
                    root_layer.startTimeCode = float(f_int)
                if float(f_int) > stage.GetEndTimeCode():
                    root_layer.endTimeCode = float(f_int)
            updates.append((prim_path, local_pts))

    return updates


# ---------------------------------------------------------------------------
# USD Graph Evaluation: apply_cache_edit
# ---------------------------------------------------------------------------


def step_cloth_live_physics(
    stage,
    cfg: dict,
    frame: int,
    mouse_pull: dict | None = None,
    cam_basis: dict | None = None,
    reset: bool = False,
    commit: bool = False,
):
    """Step live cloth physics in-place at `frame` without advancing the timeline (MD-style live drape & pull)."""
    from pxr import Sdf, Usd, UsdGeom, Vt

    if stage is None or not isinstance(cfg, dict):
        return []
    f_int = int(round(float(frame)))
    target_query = str(cfg.get("targetQuery") or "")
    col_q = str(cfg.get("colliderQuery") or "__none__").strip()
    up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y").upper()

    overlay = _find_or_create_cache_overlay(stage)
    updates = []

    with Usd.EditContext(stage, overlay):
        target_prims = _collect_target_meshes(stage, target_query, make_editable=True)
        sim_prims = [
            p
            for p in target_prims
            if not (col_q and col_q != "__none__" and _mesh_query_matches(str(p.GetPath()), col_q))
        ]
        if not sim_prims:
            return []
        mask_map = cfg.get("maskWeights") if isinstance(cfg.get("maskWeights"), dict) else {}
        skel_ctx = None

        for prim in sim_prims:
            prim_path = str(prim.GetPath())
            mesh = UsdGeom.Mesh(prim)
            pts_attr = mesh.GetPointsAttr()
            if not pts_attr:
                continue
            sample_times = list(pts_attr.GetTimeSamples())
            tc = Usd.TimeCode(float(f_int)) if sample_times else Usd.TimeCode.Default()
            raw = pts_attr.Get(tc)
            if not raw or len(raw) == 0:
                continue
            n_verts = len(raw)
            mask_np = decode_mesh_mask(mask_map.get(prim_path), n_verts)
            params_sig = _cloth_live_params_sig(cfg, prim_path, n_verts, mask_np, up_axis)

            runner = _CLOTH_LIVE_PHYSICS_RUNNERS.get(prim_path)
            if reset or runner is None or runner.get("stage") != stage or runner.get("params_sig") != params_sig or runner.get("frame") != f_int:
                init_pts = np.ascontiguousarray(raw, dtype=np.float32) if not reset else None
                binding = None
                if not prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED):
                    if skel_ctx is None:
                        skel_ctx = _build_skel_context(stage)
                    binding = skel_ctx.get(prim_path)
                    if binding is not None:
                        init_pts = _require_skinned_cloth_points(mesh, binding, Usd.TimeCode(f_int))
                runner = _build_cloth_step_runner(
                    stage,
                    prim,
                    cfg,
                    f_int,
                    initial_local_pts=init_pts,
                    do_preroll=False,
                    status_label=f"[{prim.GetName()}]",
                )
                if runner is None or "step_live" not in runner:
                    continue
                runner["frame"] = f_int
                runner["stage"] = stage
                runner["skin_binding"] = binding
                _CLOTH_LIVE_PHYSICS_RUNNERS[prim_path] = runner
                if reset:
                    local_pts = runner["initial_points"]
                else:
                    local_pts = runner["step_live"](mouse_pull, cam_basis)
            elif commit and "latest_points" in runner:
                local_pts = runner["latest_points"]
            else:
                local_pts = runner["step_live"](mouse_pull, cam_basis)

            runner["latest_points"] = local_pts.copy()
            if commit:
                if runner.get("skin_binding") is not None or prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED):
                    version = (int(cfg.get("simCacheVersion", 0) or 0), _cloth_proxy_target(cfg))
                    entry = _CLOTH_LIVE_CACHE.get(prim_path)
                    if entry is None or entry["version"] != version:
                        entry = _CLOTH_LIVE_CACHE[prim_path] = {"version": version, "frames": {}}
                    if not prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED):
                        _bake_cloth_before_start(stage, mesh, runner["skin_binding"], f_int, entry)
                    entry["frames"][f_int] = local_pts.copy()
                    _CLOTH_LIVE_RUNNERS.pop(prim_path, None)
                    tc = Usd.TimeCode(f_int)
                pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(local_pts, dtype=np.float32)), tc)
                # Also sync into live CacheMeshSession so subsequent brush edits start from the live-draped pose
                _CACHE_SESSIONS.clear()
                _WHOLE_HUMAN_SESSIONS.clear()
            updates.append((prim_path, local_pts))

    return updates


def _deinstance_prim_if_needed(stage, prim):
    """Ensure `prim` is editable in the current anonymous EditTarget by clearing ancestor instanceable flags top-down."""
    from pxr import Sdf

    if not prim or not prim.IsValid():
        return None
    path = prim.GetPath()
    while prim and prim.IsValid() and prim.IsInstanceProxy():
        cleared = False
        for prefix in path.GetPrefixes():
            anc = stage.GetPrimAtPath(prefix)
            if anc and anc.IsValid() and anc.IsInstance() and not anc.IsInstanceProxy():
                anc.SetInstanceable(False)
                cleared = True
                break
        if not cleared:
            break
        prim = stage.GetPrimAtPath(Sdf.Path(str(path)))
    return prim if (prim and prim.IsValid() and not prim.IsInstanceProxy()) else None


def _collect_target_meshes(stage, target_query: str, make_editable: bool = False):
    from pxr import Usd, UsdGeom

    matched_paths = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = str(prim.GetPath())
        if _mesh_query_matches(p, target_query):
            matched_paths.append(p)
    result = []
    for p in matched_paths:
        prim = stage.GetPrimAtPath(p)
        if not prim or not prim.IsValid():
            continue
        if prim.IsInstanceProxy():
            if make_editable:
                prim = _deinstance_prim_if_needed(stage, prim)
                if prim is None:
                    continue
            else:
                continue
        if prim.IsA(UsdGeom.Mesh):
            result.append(prim)
    return result


def apply_cache_edit(stage, cfg: dict | None, skip_deleted_paths=None):
    """Apply all enabled sculpt layers and temporal smoothing into an anonymous USD overlay."""
    import time as _time
    from pxr import Sdf, Usd, UsdGeom, Vt

    if not isinstance(cfg, dict):
        return
    layers = cfg.get("layers")
    if not isinstance(layers, list):
        layers = []
    enabled_layers = [l for l in layers if isinstance(l, dict) and l.get("enabled", True)]
    t_smooth_win = max(0, int(cfg.get("temporalSmoothFrames", 0) or 0))
    t_smooth_str = max(0.0, min(1.0, float(cfg.get("temporalSmoothStrength", 0.0) or 0.0)))

    target_query = str(cfg.get("targetQuery") or "")
    sim_enabled = bool(cfg.get("simEnabled", False))
    sim_mode = str(cfg.get("simMode") or "animated")

    skip_sim = False
    manual_sim = False
    try:
        import usd_graph as _ug

        skip_sim = bool(getattr(_ug, "_SKIP_SIMULATION", False))
        manual_sim = bool(getattr(_ug, "_INTERACTIVE_MANUAL_SIM", False))
    except Exception:
        pass

    # Per-item (per-prim) cache lookup: keyed ONLY by this CacheEdit's config +
    # the specific target meshes & collider meshes it reads (never by unrelated siblings).
    _ce_cache_key = None
    _ce_t0 = _time.perf_counter()
    if not skip_sim and not (sim_enabled and manual_sim):
        try:
            import prim_item_cache as _pic

            _pre_target_paths = []
            for _p in stage.Traverse(Usd.TraverseInstanceProxies()):
                if not _p.IsA(UsdGeom.Mesh):
                    continue
                _ps = str(_p.GetPath())
                if not _mesh_query_matches(_ps, target_query):
                    continue
                if skip_deleted_paths and (
                    _ps.rstrip("/") in skip_deleted_paths
                    or any(_ps.rstrip("/").startswith(d + "/") for d in skip_deleted_paths)
                ):
                    continue
                _pre_target_paths.append(_ps)
            if _pre_target_paths:
                _dep_paths = list(_pre_target_paths)
                if sim_enabled:
                    _col_q = str(cfg.get("colliderQuery") or "__none__").strip()
                    if _col_q and _col_q != "__none__":
                        for _cp in _collect_collider_prims(stage, _col_q, _dep_paths[0]):
                            _dep_paths.append(str(_cp.GetPath()))
                _dep_fp = _pic.fingerprint_prims(stage, _dep_paths)
                _ce_cache_key = _pic.make_item_key(
                    "cache_edit",
                    ",".join(sorted(_pre_target_paths)),
                    cfg,
                    _dep_fp,
                    extra="skinned-cloth-v2" if sim_enabled else "",
                )
                _cached_ce = _pic.get_cached_layer("cache_edit", _ce_cache_key)
                if _cached_ce is not None:
                    _pic.attach_cached_layer(stage, _cached_ce)
                    return
        except Exception:
            _ce_cache_key = None

    overlay = Sdf.Layer.CreateAnonymous("cache_edit.usda")
    stage.GetRootLayer().subLayerPaths.insert(0, overlay.identifier)

    with Usd.EditContext(stage, overlay):
        # Always de-instance matching target meshes in the private overlay so live
        # Storm & Omniverse RTX sculpting can edit `points` directly on them.
        target_prims = _collect_target_meshes(stage, target_query, make_editable=True)
        if skip_deleted_paths:
            def _is_del(p_str: str) -> bool:
                norm = p_str.rstrip("/")
                return norm in skip_deleted_paths or any(norm.startswith(d + "/") for d in skip_deleted_paths)
            target_prims = [p for p in target_prims if not _is_del(str(p.GetPath()))]
        if not target_prims:
            return

        skel_ctx = None

        # Step 1: Full-garment GPU cloth simulation ("Simulate in Sublayer")
        if sim_enabled and not skip_sim:
            root_layer = stage.GetRootLayer()
            col_q = str(cfg.get("colliderQuery") or "__none__").strip()
            cache_ver = (int(cfg.get("simCacheVersion", 0) or 0), _cloth_proxy_target(cfg))
            sim_prims = [
                p
                for p in target_prims
                if not (col_q and col_q != "__none__" and _mesh_query_matches(str(p.GetPath()), col_q))
            ]
            total_sim = len(sim_prims)
            for s_idx, prim in enumerate(sim_prims, start=1):
                prim_path = str(prim.GetPath())
                pts_attr = UsdGeom.Mesh(prim).GetPointsAttr()
                if not pts_attr:
                    continue
                live_entry = _CLOTH_LIVE_CACHE.get(prim_path)
                if live_entry is not None and live_entry.get("version") == cache_ver and live_entry.get("frames"):
                    # Replay interactively simulated frames from cache without re-simulating
                    sorted_items = sorted(live_entry["frames"].items())
                    min_f = float(sorted_items[0][0])
                    max_f = float(sorted_items[-1][0])
                    if not stage.HasAuthoredTimeCodeRange():
                        root_layer.startTimeCode = min_f
                        root_layer.endTimeCode = max_f
                    else:
                        if min_f < stage.GetStartTimeCode():
                            root_layer.startTimeCode = min_f
                        if max_f > stage.GetEndTimeCode():
                            root_layer.endTimeCode = max_f
                    if "skin_prefix" in live_entry:
                        _set_cloth_skin_baked(prim)
                        sorted_items = [*live_entry["skin_prefix"].items(), *sorted_items]
                    for t_i, arr in sorted_items:
                        pts_attr.Set(
                            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)),
                            float(t_i),
                        )
                    continue
                if manual_sim:
                    # In interactive viewport mode, never auto-run cloth simulation on graph compile
                    # or parameter tweaks; simulation only advances when the user clicks Simulate.
                    continue
                label = f"[{s_idx}/{total_sim} {prim.GetName()}]" if total_sim > 1 else f"[{prim.GetName()}]"
                if skel_ctx is None:
                    skel_ctx = _build_skel_context(stage)
                binding = skel_ctx.get(prim_path)
                sim_times, sim_frames = _simulate_cloth_mesh(stage, prim, cfg, status_label=label, skin_binding=binding)
                if not sim_frames:
                    continue
                if binding is not None:
                    if sim_mode == "static" or len(sim_frames) == 1:
                        _set_cloth_skin_baked(prim)
                    else:
                        _bake_cloth_before_start(stage, UsdGeom.Mesh(prim), binding, int(sim_times[0]), {})
                if sim_mode == "static" or len(sim_frames) == 1:
                    pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(sim_frames[0], dtype=np.float32)))
                else:
                    min_f = float(sim_times[0])
                    max_f = float(sim_times[-1])
                    if not stage.HasAuthoredTimeCodeRange():
                        root_layer.startTimeCode = min_f
                        root_layer.endTimeCode = max_f
                    else:
                        if min_f < stage.GetStartTimeCode():
                            root_layer.startTimeCode = min_f
                        if max_f > stage.GetEndTimeCode():
                            root_layer.endTimeCode = max_f
                    for t, arr in zip(sim_times, sim_frames):
                        pts_attr.Set(
                            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(arr, dtype=np.float32)),
                            float(t),
                        )

        has_any_delta = any(
            isinstance(l.get("deltas"), dict) and len(l["deltas"]) > 0
            for l in enabled_layers
        )
        if not has_any_delta and (t_smooth_win <= 0 or t_smooth_str <= 0.0):
            return
        for prim in target_prims:
            prim_path = str(prim.GetPath())
            mesh = UsdGeom.Mesh(prim)
            pts_attr = mesh.GetPointsAttr()
            if not pts_attr:
                continue

            # Gather decoded deltas for this prim from enabled layers
            prim_layers = []
            sample_times = list(pts_attr.GetTimeSamples())
            ref_pts = pts_attr.Get(sample_times[0] if sample_times else Usd.TimeCode.Default())
            if not ref_pts:
                continue
            n_verts = len(ref_pts)

            for layer in enabled_layers:
                deltas_map = layer.get("deltas")
                if not isinstance(deltas_map, dict):
                    continue
                d_entry = deltas_map.get(prim_path)
                d_arr = decode_mesh_delta(d_entry, n_verts)
                if d_arr is None:
                    continue
                weight = float(layer.get("weight", 1.0))
                if abs(weight) <= 1.0e-7:
                    continue
                prim_layers.append((layer, weight, d_arr))

            if not prim_layers and (t_smooth_win <= 0 or t_smooth_str <= 0.0 or len(sample_times) < 2):
                continue

            bake_layer = next(
                (
                    layer
                    for layer in enabled_layers
                    if layer.get("bakeSkinning")
                    and isinstance(layer.get("deltas"), dict)
                    and prim_path in layer["deltas"]
                ),
                None,
            )
            if bake_layer is not None and not prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED):
                if skel_ctx is None:
                    skel_ctx = _build_skel_context(stage)
                binding = skel_ctx.get(prim_path)
                if binding is not None:
                    bake_tc = Usd.TimeCode(float(bake_layer.get("centerFrame", 0.0)))
                    baked_base = _skinned_cloth_local_points(mesh, binding, bake_tc)
                    if baked_base is not None:
                        ref_pts = Vt.Vec3fArray.FromNumpy(baked_base)
                        sample_times = []
                        _set_cloth_skin_baked(prim)

            if not sample_times:
                # Check if any enabled layer uses temporal animation (frameRange / singleFrame)
                has_temporal = any(
                    str(layer.get("mode") or "frameRange") in ("frameRange", "singleFrame")
                    for layer, _w, _d in prim_layers
                )
                if not has_temporal:
                    # Purely static sculpt (allFrames): write a single default points value
                    base_np = np.asarray(ref_pts, dtype=np.float32).copy()
                    acc = np.zeros_like(base_np)
                    for _layer, weight, d_arr in prim_layers:
                        acc += weight * d_arr
                    out_np = np.ascontiguousarray(base_np + acc, dtype=np.float32)
                    pts_attr.Set(Vt.Vec3fArray.FromNumpy(out_np))
                    continue

                # Animate static mesh over the union of all temporal layer envelopes
                min_f = None
                max_f = None
                for layer, _w, _d in prim_layers:
                    mode = str(layer.get("mode") or "frameRange")
                    if mode == "allFrames":
                        continue
                    c = float(layer.get("centerFrame", 0.0))
                    if mode == "singleFrame":
                        lo = math.floor(c) - 1
                        hi = math.ceil(c) + 1
                    else:
                        fi = max(0.0, float(layer.get("fadeIn", 8.0)))
                        fo = max(0.0, float(layer.get("fadeOut", 8.0)))
                        lo = math.floor(c - fi) - 1
                        hi = math.ceil(c + fo) + 1
                    min_f = lo if min_f is None else min(min_f, lo)
                    max_f = hi if max_f is None else max(max_f, hi)

                if min_f is None or max_f is None:
                    min_f, max_f = 0, 0
                if min_f < 0 and all(float(l.get("centerFrame", 0.0)) >= 0.0 for l, _w, _d in prim_layers):
                    min_f = 0
                if max_f - min_f > 2000:
                    max_f = min_f + 2000

                sample_times = [float(f) for f in range(int(min_f), int(max_f) + 1)]
                # Ensure root layer time range covers the generated animation
                root_layer = stage.GetRootLayer()
                if not stage.HasAuthoredTimeCodeRange():
                    root_layer.startTimeCode = float(min_f)
                    root_layer.endTimeCode = float(max_f)
                else:
                    if float(min_f) < stage.GetStartTimeCode():
                        root_layer.startTimeCode = float(min_f)
                    if float(max_f) > stage.GetEndTimeCode():
                        root_layer.endTimeCode = float(max_f)

                base_static_np = np.asarray(ref_pts, dtype=np.float32)
                frame_pts = []
                for t in sample_times:
                    p_np = base_static_np.copy()
                    for layer, weight, d_arr in prim_layers:
                        tw = compute_temporal_weight(t, layer)
                        if tw > 0.0:
                            p_np += (weight * tw) * d_arr
                    frame_pts.append(p_np)
            else:
                # Animated mesh: evaluate across all existing time samples
                frame_pts = []
                for t in sample_times:
                    raw = pts_attr.Get(t)
                    if raw is None or len(raw) != n_verts:
                        frame_pts.append(None)
                        continue
                    p_np = np.asarray(raw, dtype=np.float32).copy()
                    for layer, weight, d_arr in prim_layers:
                        tw = compute_temporal_weight(float(t), layer)
                        if tw > 0.0:
                            p_np += (weight * tw) * d_arr
                    frame_pts.append(p_np)

            # Optional temporal smoothing across neighboring frames
            if t_smooth_win > 0 and t_smooth_str > 0.0 and len(sample_times) >= 3:
                smoothed = []
                n_frames = len(frame_pts)
                for idx in range(n_frames):
                    cur = frame_pts[idx]
                    if cur is None:
                        smoothed.append(None)
                        continue
                    w_sum = 0.0
                    acc = np.zeros_like(cur)
                    lo = max(0, idx - t_smooth_win)
                    hi = min(n_frames - 1, idx + t_smooth_win)
                    for j in range(lo, hi + 1):
                        pj = frame_pts[j]
                        if pj is None:
                            continue
                        w = float(t_smooth_win + 1 - abs(j - idx))
                        acc += w * pj
                        w_sum += w
                    if w_sum > 0.0:
                        avg = acc / w_sum
                        smoothed.append(cur + (avg - cur) * t_smooth_str)
                    else:
                        smoothed.append(cur)
                frame_pts = smoothed

            for t, p_np in zip(sample_times, frame_pts):
                if p_np is None:
                    continue
                pts_attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(p_np, dtype=np.float32)), t)

    if _ce_cache_key is not None:
        try:
            import prim_item_cache as _pic

            _pic.put_cached_layer("cache_edit", _ce_cache_key, overlay, elapsed_s=_time.perf_counter() - _ce_t0)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Interactive Viewport Sculpt & Cloth Physics Session
# ---------------------------------------------------------------------------


_CACHE_SESSIONS: OrderedDict[tuple, "CacheMeshSession"] = OrderedDict()
_WHOLE_HUMAN_SESSIONS: OrderedDict[tuple, "CacheMeshSession"] = OrderedDict()
_MAX_CACHE_SESSIONS = 12


def reset_cache_sessions():
    """Clear all live cache-edit GPU/CPU brush sessions and cloth simulation cache."""
    _CACHE_SESSIONS.clear()
    _WHOLE_HUMAN_SESSIONS.clear()
    _CLOTH_SIM_CACHE.clear()


def _ray_from_screen(nx: float, ny: float, cam_basis: dict):
    origin = np.asarray(cam_basis["origin"], dtype=np.float32)
    fwd = np.asarray(cam_basis["forward"], dtype=np.float32)
    right = np.asarray(cam_basis["right"], dtype=np.float32)
    up = np.asarray(cam_basis["up"], dtype=np.float32)
    aspect = float(cam_basis["aspect"])
    if cam_basis.get("orthographic"):
        ortho_hh = float(cam_basis.get("ortho_half_height", 1.0))
        ox = (nx * 2.0 - 1.0) * aspect * ortho_hh
        oy = (1.0 - ny * 2.0) * ortho_hh
        d = fwd
        dl = float(np.linalg.norm(d))
        if dl > 1.0e-8:
            d = d / dl
        return origin + right * ox + up * oy, d
    tan_hf = float(cam_basis["tan_half_fov"])
    sx = (nx * 2.0 - 1.0) * aspect * tan_hf
    sy = (1.0 - ny * 2.0) * tan_hf
    d = fwd + right * sx + up * sy
    dl = float(np.linalg.norm(d))
    if dl > 1.0e-8:
        d = d / dl
    return origin, d


def _raycast_mesh_triangles_with_face(origin: np.ndarray, ray_dir: np.ndarray, pos: np.ndarray, tris: np.ndarray):
    """Vectorized Moller-Trumbore ray-mesh intersection. Returns `(hit_pos, hit_dist, hit_normal, hit_tri_idx)`."""
    t = tris.reshape(-1, 3)
    if t.shape[0] == 0:
        return None, float("inf"), None, -1
    v0 = pos[t[:, 0]]
    v1 = pos[t[:, 1]]
    v2 = pos[t[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(ray_dir[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1.0e-7
    if not np.any(valid):
        return None, float("inf"), None, -1
    idx = np.flatnonzero(valid)
    f = 1.0 / a[idx]
    s = origin[None, :] - v0[idx]
    u = f * np.einsum("ij,ij->i", s, h[idx])
    m1 = (u >= -1.0e-5) & (u <= 1.0 + 1.0e-5)
    if not np.any(m1):
        return None, float("inf"), None, -1
    idx = idx[m1]
    f = f[m1]
    s = s[m1]
    u = u[m1]
    q = np.cross(s, e1[idx])
    v = f * np.einsum("ij,j->i", q, ray_dir)
    m2 = (v >= -1.0e-5) & (u + v <= 1.0 + 1.0e-5)
    if not np.any(m2):
        return None, float("inf"), None, -1
    idx = idx[m2]
    f = f[m2]
    q = q[m2]
    dist = f * np.einsum("ij,ij->i", e2[idx], q)
    m3 = dist > 1.0e-5
    if not np.any(m3):
        return None, float("inf"), None, -1
    idx = idx[m3]
    dist = dist[m3]
    best = int(np.argmin(dist))
    best_dist = float(dist[best])
    best_tri = int(idx[best])
    hit_pos = (origin + ray_dir * best_dist).astype(np.float32)
    fn = np.cross(e1[best_tri], e2[best_tri])
    fl = float(np.linalg.norm(fn))
    hit_normal = (fn / fl).astype(np.float32) if fl > 1.0e-8 else (-ray_dir).astype(np.float32)
    if float(np.dot(hit_normal, ray_dir)) > 0.0:
        hit_normal = -hit_normal
    return hit_pos, best_dist, hit_normal, best_tri


def _raycast_mesh_triangles(origin: np.ndarray, ray_dir: np.ndarray, pos: np.ndarray, tris: np.ndarray):
    """Vectorized Moller-Trumbore ray-mesh intersection. Returns `(hit_pos, hit_dist, hit_normal)` or `(None, inf, None)`."""
    t = tris.reshape(-1, 3)
    if t.shape[0] == 0:
        return None, float("inf"), None
    v0 = pos[t[:, 0]]
    v1 = pos[t[:, 1]]
    v2 = pos[t[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(ray_dir[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1.0e-7
    if not np.any(valid):
        return None, float("inf"), None
    idx = np.flatnonzero(valid)
    f = 1.0 / a[idx]
    s = origin[None, :] - v0[idx]
    u = f * np.einsum("ij,ij->i", s, h[idx])
    m1 = (u >= -1.0e-5) & (u <= 1.0 + 1.0e-5)
    if not np.any(m1):
        return None, float("inf"), None
    idx = idx[m1]
    f = f[m1]
    s = s[m1]
    u = u[m1]
    q = np.cross(s, e1[idx])
    v = f * np.einsum("ij,j->i", q, ray_dir)
    m2 = (v >= -1.0e-5) & (u + v <= 1.0 + 1.0e-5)
    if not np.any(m2):
        return None, float("inf"), None
    idx = idx[m2]
    f = f[m2]
    q = q[m2]
    dist = f * np.einsum("ij,ij->i", e2[idx], q)
    m3 = dist > 1.0e-5
    if not np.any(m3):
        return None, float("inf"), None
    idx = idx[m3]
    dist = dist[m3]
    best_i = int(np.argmin(dist))
    best_dist = float(dist[best_i])
    tri_i = int(idx[best_i])
    hit_pos = origin + ray_dir * best_dist
    fn = np.cross(e1[tri_i], e2[tri_i])
    fn_l = float(np.linalg.norm(fn))
    hit_normal = (fn / fn_l) if fn_l > 1.0e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if float(np.dot(hit_normal, ray_dir)) > 0.0:
        hit_normal = -hit_normal
    return hit_pos.astype(np.float32), best_dist, hit_normal.astype(np.float32)


class CacheMeshSession:
    """Live GPU/CPU sculpting and cloth physics session for one USD Mesh prim at one frame."""

    def __init__(
        self,
        prim_path: str,
        base_local_pts: np.ndarray,
        cur_local_pts: np.ndarray,
        tris: np.ndarray,
        world_mat: np.ndarray,
        inv_world_mat: np.ndarray,
        mask: np.ndarray,
        frame: float,
        is_animated: bool,
        active_layer_id: str,
        effective_layer_scale: float,
        proxy_target: int,
    ):
        self.prim_path = prim_path
        self.anatomy_joint_frames = {}
        self.mirror_skin_binding = None
        self.mirror_rest_points = None
        self.base_local_pts = np.ascontiguousarray(base_local_pts, dtype=np.float32)
        self.world_mat = np.ascontiguousarray(world_mat, dtype=np.float32)
        self.inv_world_mat = np.ascontiguousarray(inv_world_mat, dtype=np.float32)
        self.frame = float(frame)
        self.is_animated = bool(is_animated)
        self.active_layer_id = active_layer_id
        self.effective_layer_scale = float(effective_layer_scale)
        self.proxy_target = proxy_target

        self.pos_world = _points_to_world_np(cur_local_pts, self.world_mat, np)
        self.n_verts = int(self.pos_world.shape[0])
        self.mask = np.ascontiguousarray(mask, dtype=np.float32)
        self.vel_world = np.zeros_like(self.pos_world, dtype=np.float32)

        import cloth_proxy as cp

        self.tris = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1)
        self.use_proxy = self.n_verts > cp.PROXY_VERTEX_THRESHOLD
        self._proxy = None
        self.n_sim = self.n_verts
        self.proxy_pos: np.ndarray | None = None
        self.proxy_start_pos: np.ndarray | None = None
        self.proxy_vel: np.ndarray | None = None
        self.proxy_mask: np.ndarray | None = None
        self.adj_offsets = None
        self.adj_neighbors = None

        if self.use_proxy:
            self._proxy = cp.build_cloth_proxy(self.pos_world, self.tris, target_nodes=proxy_target)
            self.n_sim = int(self._proxy["n_proxy"])
            self.proxy_pos = self._proxy["proxy_pos"].copy()
            self.proxy_start_pos = self.proxy_pos.copy()
            self.proxy_vel = np.zeros_like(self.proxy_pos, dtype=np.float32)
            self.proxy_mask = cp.aggregate_proxy_mask(self.mask, self._proxy["vert_to_cluster"], self.n_sim)
            self.edge_v0 = self._proxy["edge_v0"]
            self.edge_v1 = self._proxy["edge_v1"]
            self.edge_rest = self._proxy["edge_rest"]
            self.bend_v0 = self._proxy["bend_v0"]
            self.bend_v1 = self._proxy["bend_v1"]
            self.bend_rest = self._proxy["bend_rest"]
        else:
            topo = _extract_mesh_topology(self.pos_world, self.tris)
            self.tris = topo["tris"]
            self.edge_v0 = topo["edge_v0"]
            self.edge_v1 = topo["edge_v1"]
            self.edge_rest = topo["edge_rest"]
            self.bend_v0 = topo["bend_v0"]
            self.bend_v1 = topo["bend_v1"]
            self.bend_rest = topo["bend_rest"]
            self.adj_offsets = topo["adj_offsets"]
            self.adj_neighbors = topo["adj_neighbors"]

        self.stroke_id = -1
        self.stroke_hit_pos: np.ndarray | None = None
        self.stroke_hit_depth: float = 0.0
        self.stroke_start_world: np.ndarray | None = None
        self.stroke_brush_weights: np.ndarray | None = None
        self.undo_stack: list[tuple[np.ndarray, np.ndarray]] = []
        self.dirty = False
        self.mask_dirty = False

        # Warp GPU buffers (lazily allocated)
        self._wp = None
        self._dev = None
        self._gpu_ready = False
        self._wp_pos = None
        self._wp_prev_pos = None
        self._wp_stroke_start = None
        self._wp_local_out = None
        self._wp_vel = None
        self._wp_normals = None
        self._wp_mask = None
        self._wp_inv_mass = None
        self._wp_brush_w = None
        self._wp_tris = None
        self._wp_e0 = None
        self._wp_e1 = None
        self._wp_erest = None
        self._wp_b0 = None
        self._wp_b1 = None
        self._wp_brest = None
        self._wp_adj_off = None
        self._wp_adj_nbr = None
        self._wp_corr_sum = None
        self._wp_corr_cnt = None
        self._wp_tmp_pos = None
        self._collider_key = None
        self._wp_collider_mesh = None
        self._wp_collider_pts = None
        self._wp_collider_tris = None
        self._newton_brush_solver = None
        self._newton_brush_sig = None

        self._init_gpu()

    def _init_gpu(self):
        import cloth_kernels as ck

        wp, dev = ck.get_warp()
        if wp is None or dev is None:
            return
        self._wp = wp
        self._dev = dev
        self._wp_pos = wp.array(self.pos_world, dtype=wp.vec3, device=dev)
        self._wp_prev_pos = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_stroke_start = wp.array(self.pos_world, dtype=wp.vec3, device=dev)
        self._wp_local_out = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_tmp_pos = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_vel = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_normals = wp.zeros(self.n_verts, dtype=wp.vec3, device=dev)
        self._wp_mask = wp.array(self.mask, dtype=float, device=dev)
        self._wp_inv_mass = wp.zeros(self.n_verts, dtype=float, device=dev)
        self._wp_brush_w = wp.zeros(self.n_verts, dtype=float, device=dev)
        self._wp_tris = wp.array(self.tris, dtype=int, device=dev)
        self._wp_e0 = wp.array(self.edge_v0, dtype=int, device=dev)
        self._wp_e1 = wp.array(self.edge_v1, dtype=int, device=dev)
        self._wp_erest = wp.array(self.edge_rest, dtype=float, device=dev)
        self._wp_b0 = wp.array(self.bend_v0, dtype=int, device=dev)
        self._wp_b1 = wp.array(self.bend_v1, dtype=int, device=dev)
        self._wp_brest = wp.array(self.bend_rest, dtype=float, device=dev)
        if self.adj_offsets is not None and self.adj_neighbors is not None:
            self._wp_adj_off = wp.array(self.adj_offsets, dtype=int, device=dev)
            self._wp_adj_nbr = wp.array(self.adj_neighbors, dtype=int, device=dev)
        self._wp_corr_sum = wp.zeros(self.n_sim, dtype=wp.vec3, device=dev)
        self._wp_corr_cnt = wp.zeros(self.n_sim, dtype=int, device=dev)

        # Compact proxy GPU buffers when solving dense meshes via coarse cloth proxy
        self._wp_p_pos = None
        self._wp_p_prev_pos = None
        self._wp_p_start = None
        self._wp_p_vel = None
        self._wp_p_normals = None
        self._wp_p_mask = None
        self._wp_p_inv_mass = None
        self._wp_p_brush_w = None
        self._wp_p_tris = None
        self._wp_bind_idx = None
        self._wp_bind_w = None
        self._wp_p_rot = None
        self._wp_p_adj_off = None
        self._wp_p_adj_nbr = None
        if self.use_proxy and self._proxy is not None:
            self._wp_p_pos = wp.array(self.proxy_pos, dtype=wp.vec3, device=dev)
            self._wp_p_prev_pos = wp.zeros(self.n_sim, dtype=wp.vec3, device=dev)
            self._wp_p_start = wp.array(self.proxy_pos, dtype=wp.vec3, device=dev)
            self._wp_p_vel = wp.zeros(self.n_sim, dtype=wp.vec3, device=dev)
            self._wp_p_normals = wp.array(self._proxy["proxy_normals"], dtype=wp.vec3, device=dev)
            self._wp_p_mask = wp.array(self.proxy_mask, dtype=float, device=dev)
            self._wp_p_inv_mass = wp.zeros(self.n_sim, dtype=float, device=dev)
            self._wp_p_brush_w = wp.zeros(self.n_sim, dtype=float, device=dev)
            self._wp_p_tris = wp.array(self._proxy["tris"], dtype=int, device=dev)
            self._wp_bind_idx = wp.array(self._proxy["bind_idx"], dtype=int, device=dev)
            self._wp_bind_w = wp.array(self._proxy["bind_w"], dtype=float, device=dev)
            self._wp_p_rot = wp.zeros(self.n_sim, dtype=wp.mat33, device=dev)
            self._wp_p_adj_off = wp.array(self._proxy["adj_offsets"], dtype=int, device=dev)
            self._wp_p_adj_nbr = wp.array(self._proxy["adj_neighbors"], dtype=int, device=dev)

        self._gpu_ready = True
        self._recompute_normals_gpu()

    def _ecorche_settings(self, cfg):
        """Invalidate fitted anatomy for any source revision or alignment edit."""
        import json as _json
        import os
        cfg = cfg if isinstance(cfg, dict) else {}
        raw_path = cfg.get("ecorchePath")
        if raw_path == "__procedural__":
            path = None
        elif raw_path:
            path = raw_path
        else:
            # Fall back to global Applications -> Anatomy / Écorché default in applications.json
            path = None
            appdata = os.environ.get("APPDATA")
            if appdata:
                apps_json = os.path.join(appdata, "com.orchflow.desktop", "applications.json")
                try:
                    st = os.stat(apps_json)
                    cache_sig = (apps_json, st.st_mtime_ns, st.st_size)
                    cached = getattr(CacheMeshSession, "_global_ecorche_cache", None)
                    if cached and cached[0] == cache_sig:
                        path = cached[1]
                    else:
                        with open(apps_json, "r", encoding="utf-8") as fh:
                            data = _json.load(fh)
                        cand = str(data.get("defaultEcorchePath") or "").strip()
                        path = cand if cand else None
                        CacheMeshSession._global_ecorche_cache = (cache_sig, path)
                except Exception:
                    path = None
        offset = tuple(cfg.get("ecorcheOffset") or (0., 0., 0.))
        scale = tuple(cfg.get("ecorcheScale") or (1., 1., 1.))
        revision = None
        if path:
            try:
                info = os.stat(path)
                revision = (info.st_mtime_ns, info.st_size)
            except OSError:
                pass
        signature = (path, offset, scale, revision)
        if getattr(self, "_ecorche_sig", None) != signature:
            self.newton_tissue = None
            self._cached_ecorche_bodies = None
            self._ecorche_path, self._ecorche_offset, self._ecorche_scale = path, offset, scale
            self._ecorche_sig = signature
        return path, offset, scale

    def _ensure_anatomy_atlas(self, stage):
        if not hasattr(self, "anatomy_atlas"):
            import anatomy_brush
            rest = _points_to_world_np(self.base_local_pts, self.world_mat, np)
            self.anatomy_atlas = anatomy_brush.build_atlas(
                stage.GetPrimAtPath(self.prim_path), rest, _recompute_normals_cpu(rest, self.tris),
                self.anatomy_joint_frames,
            )
            if self.anatomy_atlas is not None:
                self.anatomy_atlas.triangles = self.tris.reshape(-1, 3)
        return self.anatomy_atlas

    def _prepare_anatomy_solver(self, cfg, stage, gravity, sag_gravity, *, cached_only=False, force_refit=False):
        from anatomy_fit_cache import fingerprint, decode
        from newton_tissue import NewtonTissueSession
        path, offset, scale = self._ecorche_settings(cfg)
        if not force_refit and getattr(self, "newton_tissue", None) is not None:
            return self.newton_tissue
        atlas = self._ensure_anatomy_atlas(stage)
        if atlas is None:
            return None
        key = None
        fitted = None
        records = cfg.get("anatomyFits") or {}
        record = records.get(self.prim_path)
        try:
            key = fingerprint(atlas, path, offset, scale)
            if not force_refit:
                fitted = decode(record, key, atlas)
        except (OSError, RuntimeError, ValueError) as exc:
            sys.stderr.write(f"Anatomy fit invalidated: {exc}\n")
        if cached_only and fitted is None:
            return None
        self.sync_pos_from_gpu()
        self.newton_tissue = NewtonTissueSession(
            atlas, tris=self.tris, initial_skin=self.pos_world,
            ecorche_path=path, ecorche_offset=offset, ecorche_scale=scale,
            fitted_anatomy=fitted, gravity=gravity, gravity_strength=sag_gravity,
        )
        self._anatomy_fit_key = key
        self._loaded_anatomy_fit = record if fitted is not None else None
        return self.newton_tissue

    def _ensure_fine_adj(self):
        """Lazily build fine-mesh 1-ring CSR adjacency for sculpt brushes."""
        if self.adj_offsets is not None and self.adj_neighbors is not None:
            return
        topo = _extract_mesh_topology(self.pos_world, self.tris)
        self.adj_offsets = topo["adj_offsets"]
        self.adj_neighbors = topo["adj_neighbors"]
        if self._gpu_ready:
            wp = self._wp
            self._wp_adj_off = wp.array(self.adj_offsets, dtype=int, device=self._dev)
            self._wp_adj_nbr = wp.array(self.adj_neighbors, dtype=int, device=self._dev)

    def _sync_proxy_from_fine(self):
        """Refresh coarse proxy positions & mask from current fine mesh state at cloth stroke start."""
        if not self.use_proxy or self._proxy is None:
            return
        import cloth_proxy as cp

        self.sync_pos_from_gpu()
        self.sync_mask_from_gpu()
        self.proxy_pos = cp.recompute_proxy_positions(
            self.pos_world, self._proxy["vert_to_cluster"], self._proxy["cluster_counts"], self.n_sim
        )
        self.proxy_start_pos = self.proxy_pos.copy()
        self.proxy_vel.fill(0.0)
        self.proxy_mask = cp.aggregate_proxy_mask(self.mask, self._proxy["vert_to_cluster"], self.n_sim)
        if self._gpu_ready:
            self._wp_p_pos.assign(self.proxy_pos)
            self._wp_p_start.assign(self.proxy_start_pos)
            self._wp_p_vel.zero_()
            self._wp_p_mask.assign(self.proxy_mask)

    def _recompute_normals_gpu(self):
        import cloth_kernels as ck

        if not self._gpu_ready:
            return
        wp = self._wp
        self._wp_normals.zero_()
        n_tris = int(self.tris.size // 3)
        if n_tris > 0:
            wp.launch(
                ck.accum_face_normals_kernel,
                dim=n_tris,
                inputs=[self._wp_pos, self._wp_tris, self._wp_normals],
                device=self._dev,
            )
        wp.launch(
            ck.normalize_normals_kernel,
            dim=self.n_verts,
            inputs=[self._wp_normals],
            device=self._dev,
        )

    def ensure_collider(self, stage, collider_query: str):
        if not self._gpu_ready:
            return
        q = (collider_query or "").strip()
        if not q or q == "__none__":
            self._wp_collider_mesh = None
            self._collider_key = None
            return
        key = (id(stage), q, round(self.frame, 4))
        if self._collider_key == key and self._wp_collider_mesh is not None:
            return
        from pxr import Usd, UsdGeom

        collider_prims = []
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            pp = str(prim.GetPath())
            if pp == self.prim_path:
                continue
            if _mesh_query_matches(pp, q):
                collider_prims.append(prim)
        if not collider_prims:
            self._wp_collider_mesh = None
            self._collider_key = key
            return
        p_min = self.pos_world.min(axis=0) - 0.5
        p_max = self.pos_world.max(axis=0) + 0.5
        tc = Usd.TimeCode(self.frame) if self.is_animated else Usd.TimeCode.Default()
        xform_cache = UsdGeom.XformCache(tc)
        skel_ctx = _build_skel_context(stage)
        c_pts, c_tris, _ = _build_merged_collider_mesh(
            collider_prims, tc, xform_cache, p_min, p_max, np, skel_ctx=skel_ctx
        )
        if c_pts is None or c_tris is None or c_pts.shape[0] == 0 or c_tris.size == 0:
            self._wp_collider_mesh = None
            self._collider_key = key
            return
        wp = self._wp
        self._wp_collider_pts = wp.array(np.ascontiguousarray(c_pts, dtype=np.float32), dtype=wp.vec3, device=self._dev)
        self._wp_collider_tris = wp.array(np.ascontiguousarray(c_tris, dtype=np.int32), dtype=int, device=self._dev)
        self._wp_collider_mesh = wp.Mesh(points=self._wp_collider_pts, indices=self._wp_collider_tris)
        self._collider_key = key

    def ensure_anatomy_collider(self, stage, cfg: dict | None):
        """Build (or reuse) a GPU Warp BVH for external scene meshes intersecting the character (e.g. belts, armor).

        Supports Option 3 selection:
          - Explicit `anatomyColliderQuery` (or non-target `colliderQuery` fallback)
          - `"__auto__"` (default): automatically discovers visible overlapping scene meshes while
            excluding target character meshes, anatomy previews, and MetaHuman eyes/teeth/hair sub-meshes.
          - `"__none__"`: disables external scene collisions cleanly.
        """
        if not self._gpu_ready or stage is None:
            return None
        cfg = cfg if isinstance(cfg, dict) else {}
        excluded_paths = {self.prim_path}
        for pp in getattr(self, "_part_paths", ()):
            excluded_paths.add(pp)
        raw_q = str(cfg.get("anatomyColliderQuery") or "").strip()
        if not raw_q:
            cq = str(cfg.get("colliderQuery") or "").strip()
            if cq and cq != "__none__" and cq not in excluded_paths:
                raw_q = cq
            else:
                raw_q = "__auto__"
        if raw_q == "__none__":
            self._wp_anatomy_collider_mesh = None
            self._anatomy_collider_key = (id(stage), "__none__", round(self.frame, 4))
            return None

        key = (id(stage), raw_q, round(self.frame, 4))
        if getattr(self, "_anatomy_collider_key", None) == key:
            return getattr(self, "_wp_anatomy_collider_mesh", None)

        from pxr import Usd, UsdGeom

        p_min = self.pos_world.min(axis=0) - 0.12
        p_max = self.pos_world.max(axis=0) + 0.12
        tc = Usd.TimeCode(self.frame) if self.is_animated else Usd.TimeCode.Default()
        xform_cache = UsdGeom.XformCache(tc)
        bbox_cache = UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

        _AUTO_SKIP_SUBSTRS = (
            "eye", "teeth", "saliva", "cartilage", "eyelash", "eyebrow",
            "beard", "mustache", "peachfuzz", "hair", "scalp", "lash",
            "brow", "cornea", "lacrimal", "tongue", "gum",
        )
        collider_prims = []
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            pp = str(prim.GetPath())
            if pp in excluded_paths or pp.startswith("/__Sublayer"):
                continue
            img = UsdGeom.Imageable(prim)
            if img.ComputeVisibility(tc) == UsdGeom.Tokens.invisible:
                continue
            purpose = img.ComputePurpose()
            if purpose in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                continue
            if raw_q == "__auto__":
                low = prim.GetName().lower()
                if any(tok in low for tok in _AUTO_SKIP_SUBSTRS):
                    continue
                try:
                    rng = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    if rng.IsEmpty():
                        continue
                    bmin = np.array(rng.GetMin(), dtype=np.float64)
                    bmax = np.array(rng.GetMax(), dtype=np.float64)
                    if np.any(bmax < p_min) or np.any(bmin > p_max):
                        continue
                except Exception:
                    continue
                collider_prims.append(prim)
            else:
                if _mesh_query_matches(pp, raw_q):
                    collider_prims.append(prim)

        if not collider_prims:
            self._wp_anatomy_collider_mesh = None
            self._anatomy_collider_key = key
            return None

        skel_ctx = _build_skel_context(stage)
        c_pts, c_tris, _ = _build_merged_collider_mesh(
            collider_prims, tc, xform_cache, p_min, p_max, np, skel_ctx=skel_ctx
        )
        if c_pts is None or c_tris is None or c_pts.shape[0] == 0 or c_tris.size == 0:
            self._wp_anatomy_collider_mesh = None
            self._anatomy_collider_key = key
            return None
        wp = self._wp
        self._wp_anat_col_pts = wp.array(np.ascontiguousarray(c_pts, dtype=np.float32), dtype=wp.vec3, device=self._dev)
        self._wp_anat_col_tris = wp.array(np.ascontiguousarray(c_tris.ravel(), dtype=np.int32), dtype=int, device=self._dev)
        self._wp_anatomy_collider_mesh = wp.Mesh(points=self._wp_anat_col_pts, indices=self._wp_anat_col_tris)
        self._anatomy_collider_key = key
        return self._wp_anatomy_collider_mesh

    def sync_pos_from_gpu(self):
        if self._gpu_ready:
            self.pos_world = self._wp_pos.numpy()

    def sync_pos_to_gpu(self):
        if self._gpu_ready:
            self._wp_pos.assign(np.ascontiguousarray(self.pos_world, dtype=np.float32))
            self._wp_vel.zero_()
            self._recompute_normals_gpu()

    def sync_mask_from_gpu(self):
        if self._gpu_ready:
            self.mask = self._wp_mask.numpy()

    def push_undo(self):
        self.sync_pos_from_gpu()
        self.sync_mask_from_gpu()
        self.undo_stack.append((self.pos_world.copy(), self.mask.copy()))
        if len(self.undo_stack) > 24:
            self.undo_stack.pop(0)

    def undo_stroke(self) -> bool:
        if not self.undo_stack:
            return False
        prev_pos, prev_mask = self.undo_stack.pop()
        self.pos_world = prev_pos
        self.mask = prev_mask
        self.vel_world.fill(0.0)
        if self._gpu_ready:
            self._wp_pos.assign(self.pos_world)
            self._wp_mask.assign(self.mask)
            self._wp_vel.zero_()
            self._recompute_normals_gpu()
        self.dirty = True
        return True

    def clear_mask(self):
        self.push_undo()
        self.mask.fill(0.0)
        if self._gpu_ready:
            self._wp_mask.zero_()
        self.mask_dirty = True

    def invert_mask(self):
        self.push_undo()
        self.mask = np.ascontiguousarray(1.0 - self.mask, dtype=np.float32)
        if self._gpu_ready:
            self._wp_mask.assign(self.mask)
        self.mask_dirty = True

    def get_local_points(self, return_gpu: bool = False):
        """Return USD-local points as Warp GPU array (for RTX DLPack) or NumPy float32 array."""
        import cloth_kernels as ck

        if return_gpu and self._gpu_ready:
            wp = self._wp
            m = self.inv_world_mat
            wp.launch(
                ck.world_to_local_kernel,
                dim=self.n_verts,
                inputs=[
                    self._wp_pos,
                    self._wp_local_out,
                    wp.vec3(float(m[0, 0]), float(m[0, 1]), float(m[0, 2])),
                    wp.vec3(float(m[1, 0]), float(m[1, 1]), float(m[1, 2])),
                    wp.vec3(float(m[2, 0]), float(m[2, 1]), float(m[2, 2])),
                    wp.vec3(float(m[3, 0]), float(m[3, 1]), float(m[3, 2])),
                ],
                device=self._dev,
            )
            wp.synchronize_device(self._dev)
            return self._wp_local_out
        self.sync_pos_from_gpu()
        m = self.inv_world_mat
        return np.ascontiguousarray(self.pos_world @ m[:3, :3] + m[3, :3], dtype=np.float32)

    def apply_mirrored_brush(self, brush, cam_basis, cfg, stage):
        from pxr import Sdf, Usd, UsdGeom, Vt
        from cache_symmetry import mirror_delta, mirror_pairs

        if not hasattr(self, 'mirror_geometry'):
            authored = self.mirror_rest_points
            self.mirror_geometry = None
            if authored is not None and len(authored) == self.n_verts:
                rest = np.asarray(authored, dtype=np.float64)
                pairs = mirror_pairs(rest)
                frames = np.broadcast_to(self.world_mat[:3, :3], (self.n_verts, 3, 3))
                binding = self.mirror_skin_binding
                if binding is not None:
                    tc = Usd.TimeCode(self.frame)
                    base = _compute_skinned_points(binding, authored, tc)
                    if base is None:
                        return self.apply_brush(brush, cam_basis, cfg, stage)
                    span = max(1e-5, np.linalg.norm(np.ptp(rest, axis=0)) * .01)
                    basis = []
                    for direction in np.eye(3) * span:
                        probe = Vt.Vec3fArray.FromNumpy(np.asarray(rest + direction, dtype=np.float32))
                        posed = _compute_skinned_points(binding, probe, tc)
                        if posed is None:
                            return self.apply_brush(brush, cam_basis, cfg, stage)
                        basis.append((np.asarray(posed) - np.asarray(base)) / span)
                    skel_world = UsdGeom.XformCache(tc).GetLocalToWorldTransform(binding[1].GetPrim())
                    frames = np.stack(basis, axis=1) @ np.asarray(skel_world)[:3, :3]
                usable = np.abs(np.linalg.det(frames)) > 1e-12
                pairs[~usable | ~usable[np.maximum(pairs, 0)]] = -1
                safe_frames = np.where(usable[:, None, None], frames, np.eye(3))
                self.mirror_geometry = pairs, frames, np.linalg.inv(safe_frames)
        if self.mirror_geometry is None:
            return self.apply_brush(brush, cam_basis, cfg, stage)

        self.sync_pos_from_gpu()
        self.sync_mask_from_gpu()
        pos, mask = self.pos_world.copy(), self.mask.copy()
        if not self.apply_brush(brush, cam_basis, cfg, stage):
            return False
        pairs, frames, inverse = self.mirror_geometry
        if brush.get('tool') in ('mask', 'unmask'):
            self.sync_mask_from_gpu()
            self.mask = np.asarray(np.clip(mask + mirror_delta(self.mask - mask, pairs), 0, 1),
                                   dtype=np.float32)
            if self._gpu_ready:
                self._wp_mask.assign(self.mask)
        else:
            self.sync_pos_from_gpu()
            if brush.get('tool') == 'grab':
                pos = self.stroke_start_world
            delta = mirror_delta(self.pos_world - pos, pairs, frames, inverse, mask)
            if brush.get('tool') in ('bone', 'cartilage') and not brush.get('invert'):
                from anatomy_brush import limit_outward_displacement

                limit_outward_displacement(self.anatomy_atlas, pos, delta, soften=False)
            self.pos_world = np.asarray(pos + delta, dtype=np.float32)
            if self._gpu_ready:
                self._wp_pos.assign(self.pos_world)
        return True

    def apply_brush(self, brush: dict, cam_basis: dict, cfg: dict, stage) -> bool:
        """Apply one interactive sculpt or cloth physics brush sample."""
        import cloth_kernels as ck
        from pxr import UsdGeom

        tool = str(brush.get("tool") or "grab")
        sim_scale = max(1.0e-4, min(10000.0, float(cfg.get("clothSimScale", 1.0) or 1.0)))
        unit_scale = _effective_cloth_unit_scale(stage, self.world_mat, sim_scale)
        fallback_radius = max(1.0e-4, float(brush.get("radius", 0.08)) * unit_scale)
        screen_rad_frac = brush.get("screenRadiusFrac")
        screen_rad_frac = float(screen_rad_frac) if isinstance(screen_rad_frac, (int, float)) and screen_rad_frac > 0.0 else None
        tan_hf = float(cam_basis.get("tan_half_fov", 0.41421356))
        strength = max(0.0, min(4.0, float(brush.get("strength", 0.6))))
        invert = bool(brush.get("invert", False))
        backface_mask = 1 if brush.get("backfaceMask", True) else 0
        new_stroke = bool(brush.get("newStroke", False))
        stroke_id = int(brush.get("strokeId", 0))
        nx = float(brush.get("nx", 0.5))
        ny = float(brush.get("ny", 0.5))
        prev_nx = float(brush.get("prevNx", nx))
        prev_ny = float(brush.get("prevNy", ny))

        origin, ray_dir = _ray_from_screen(nx, ny, cam_basis)
        prev_origin, prev_ray_dir = _ray_from_screen(prev_nx, prev_ny, cam_basis)
        cam_fwd = np.asarray(cam_basis["forward"], dtype=np.float32)

        def _world_radius_at_depth(depth: float) -> float:
            if screen_rad_frac is not None:
                if cam_basis.get("orthographic"):
                    return max(1.0e-4, float(cam_basis.get("ortho_half_height", 1.0)) * screen_rad_frac)
                if depth > 1.0e-5:
                    return max(1.0e-4, depth * tan_hf * screen_rad_frac)
            return fallback_radius

        def _pick_surface(ray_o: np.ndarray, ray_d: np.ndarray):
            hp, hd, hn = _raycast_mesh_triangles(ray_o, ray_d, self.pos_world, self.tris)
            if hp is not None:
                return hp, hd, hn
            # Fallback: closest vertex to ray within brush radius (catches edges / thin strips)
            rel = self.pos_world - ray_o[None, :]
            proj = np.einsum("ij,j->i", rel, ray_d)
            in_front = proj > 1.0e-4
            if not np.any(in_front):
                return None, float("inf"), None
            idx = np.flatnonzero(in_front)
            perp = rel[idx] - proj[idx, None] * ray_d[None, :]
            perp_d = np.linalg.norm(perp, axis=1)
            best = int(np.argmin(perp_d))
            depth_b = float(proj[idx[best]])
            tol_r = _world_radius_at_depth(depth_b)
            if float(perp_d[best]) <= tol_r * 1.15:
                vi = int(idx[best])
                return self.pos_world[vi].copy(), depth_b, (-ray_d).astype(np.float32)
            return None, float("inf"), None

        def _backface_ref_dir(hit_n: np.ndarray, ref_pts: np.ndarray, hp: np.ndarray) -> np.ndarray:
            """Return a direction pointing away from the clicked surface side so
            `dot(vertex_normal, ref_dir) > 0.25` masks only the opposite side,
            regardless of mesh winding or double-sided open cloth orientation."""
            # Check how vertex normals near hit_pos align with camera-facing hit_n
            d2 = np.sum((ref_pts - hp[None, :]) ** 2, axis=1)
            nearest_v = int(np.argmin(d2))
            v_norms = _recompute_normals_cpu(ref_pts, self.tris)
            vn = v_norms[nearest_v]
            # If the mesh's own vertex normal at the hit point opposes hit_n (e.g.
            # sculpting the inside of an open cloth sheet or flipped winding),
            # flip the reference direction so the clicked side is never masked out.
            if float(np.dot(vn, hit_n)) < 0.0:
                return hit_n.astype(np.float32)
            return (-hit_n).astype(np.float32)

        radius = fallback_radius
        if tool in ("muscle", "fat", "bone", "cartilage", "skinStretch") or brush.get("anatomyRelax") or brush.get("anatomyGlobal") or brush.get("anatomyPrepare") or brush.get("anatomyReset"):
            import anatomy_brush
            if self._ensure_anatomy_atlas(stage) is None:
                return False
        if brush.get("anatomyReset"):
            self.push_undo()
            self.sync_pos_from_gpu()
            if hasattr(self, "newton_tissue") and self.newton_tissue is not None:
                new_skin = self.newton_tissue.reset_to_rest()
            else:
                new_skin = self.anatomy_atlas.rest.astype(np.float32).copy()
            self.pos_world[:] = new_skin
            self.sync_pos_to_gpu()
            self.dirty = True
            return True
        if brush.get("anatomyPrepare"):
            gravity = (0, 0, -1) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0, -1, 0)
            sag_gravity = float(
                brush.get("anatomyGravity")
                if brush.get("anatomyGravity") is not None
                else (cfg.get("anatomyGravity", 0.65) if isinstance(cfg, dict) else 0.65)
            )
            try:
                # Explicitly clicking Fit refits anatomy to the LIVE sculpted mesh surface
                # (so skull, jaw, zygoma, and body scale cleanly to any sculpted changes!)
                self.sync_pos_from_gpu()
                if self.anatomy_atlas is not None and len(self.pos_world) == len(self.anatomy_atlas.rest):
                    delta_max = float(np.max(np.linalg.norm(self.pos_world - self.anatomy_atlas.rest, axis=1)))
                    if delta_max > 1.0e-4:
                        live_rest = self.pos_world.astype(np.float32).copy()
                        live_norms = _recompute_normals_cpu(live_rest, self.tris)
                        self.anatomy_atlas.rest = live_rest
                        self.anatomy_atlas.normals = live_norms
                        head_sub = getattr(self.anatomy_atlas, "head_sub_atlas", None)
                        weld = getattr(self, "_weld_map", None)
                        if head_sub is not None and weld is not None:
                            _b_pts, h_pts = weld.split(live_rest)
                            head_sub.rest = h_pts.astype(np.float32).copy()
                            if getattr(head_sub, "triangles", None) is not None:
                                head_sub.normals = _recompute_normals_cpu(head_sub.rest, head_sub.triangles)
                        # Force fresh fit against the updated sculpted skin
                        self.newton_tissue = None
                        self._cached_ecorche_bodies = None
                self._prepare_anatomy_solver(cfg, stage, gravity, sag_gravity, force_refit=True)
                if brush.get("skinTension") is not None:
                    self.newton_tissue.set_skin_tension(float(brush["skinTension"]))
                # Warm up the CUDA VBD kernel with 1 zero-gravity step without modifying skin
                self.newton_tissue.set_gravity_strength(0.0)
                self.newton_tissue.relax_and_solve(substeps=1)
                self.newton_tissue.set_gravity_strength(sag_gravity)
            except Exception as exc:
                self._anatomy_prepare_failed = True
                sys.stderr.write(f"Anatomy solver prepare failed: {exc}\n")
            return False
        if brush.get("anatomyRelax") or brush.get("anatomyGlobal"):
            if brush.get("anatomyGlobal") or brush.get("commitUsd"):
                self.push_undo()
            continuous = bool(brush.get("anatomyRelax") and not brush.get("commitUsd"))
            if not continuous or not getattr(self, "_anatomy_live_synced", False):
                self.sync_pos_from_gpu()
                self.sync_mask_from_gpu()
            self._anatomy_live_synced = continuous
            gravity = (0, 0, -1) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0, -1, 0)
            sag_gravity = float(
                brush.get("anatomyGravity")
                if brush.get("anatomyGravity") is not None
                else (cfg.get("anatomyGravity", 0.65) if isinstance(cfg, dict) else 0.65)
            )
            anatomy_intensity = float(
                brush.get("anatomyIntensity")
                if brush.get("anatomyIntensity") is not None
                else (cfg.get("anatomyIntensity", 1.0) if isinstance(cfg, dict) else 1.0)
            )
            try:
                # Reuse the already-fitted solver (or cached anatomyFits); only explicit
                # Fit (anatomyPrepare) should force a full 642-mesh Z-Anatomy refit!
                self._prepare_anatomy_solver(cfg, stage, gravity, sag_gravity, force_refit=False)
                if self.newton_tissue is None:
                    return False
                if hasattr(self.newton_tissue, "set_external_collider"):
                    ext_col = self.ensure_anatomy_collider(stage, cfg)
                    col_margin = float(cfg.get("clothCollisionMargin", 0.002) if isinstance(cfg, dict) else 0.002)
                    self.newton_tissue.set_external_collider(ext_col, margin=min(max(col_margin, 0.001), 0.015))
                self.newton_tissue.set_gravity_strength(sag_gravity)
                if brush.get("skinTension") is not None:
                    self.newton_tissue.set_skin_tension(float(brush["skinTension"]))
                if brush.get("simIterations") is not None and hasattr(self.newton_tissue, "solver"):
                    self.newton_tissue.solver.iterations = max(1, min(32, int(brush["simIterations"])))
                n_sub = max(1, min(32, int(brush.get("simSubsteps") or (10 if brush.get("anatomyGlobal") else 16))))
                if brush.get("anatomyGlobal"):
                    g_tool = tool if tool in ("fat", "muscle", "skinStretch") else "fat"
                    global_amt = float(brush.get("anatomyGlobalAmount", 150.0))
                    if invert and g_tool == "skinStretch":
                        global_amt = -global_amt
                    new_skin = self.newton_tissue.apply_global_and_solve(
                        g_tool, global_amt, intensity=anatomy_intensity, substeps=n_sub,
                        progress=brush.get("_anatomyProgress"),
                    )
                else:
                    live_step = not brush.get("commitUsd")
                    relax_sub = 1 if live_step else 0
                    new_skin = self.newton_tissue.relax_and_solve(substeps=relax_sub, dt=1.0/30.0, live=live_step)
                mobility = np.clip(1.0 - self.mask, 0.0, 1.0)
                if getattr(self.newton_tissue, "boundary_pin", None) is not None:
                    mobility = np.where(self.newton_tissue.boundary_pin, 0.0, mobility)
                if self.anatomy_atlas.protection is not None:
                    mobility *= (1.0 - self.anatomy_atlas.protection) ** 2
                delta = (new_skin - self.pos_world) * mobility[:, None]
                if not np.isfinite(delta).all():
                    delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                hard_pin = np.zeros(len(delta), dtype=bool)
                if getattr(self.newton_tissue, "boundary_pin", None) is not None:
                    hard_pin |= self.newton_tissue.boundary_pin
                if self.anatomy_atlas.protection is not None:
                    hard_pin |= self.anatomy_atlas.protection > 0.85
                hard_pin |= self.mask > 0.95
                is_conforming_anat = bool(getattr(self.newton_tissue, "cage", {}).get("is_conforming"))
                n_smooth = (
                    0
                    if (brush.get("anatomyRelax") and not brush.get("commitUsd")) or is_conforming_anat
                    else (6 if getattr(self.newton_tissue, "_anatomical_muscle_mesh", None) is not None else 12)
                )
                if n_smooth:
                    self._ensure_fine_adj()
                offsets_a = self.adj_offsets
                neighbors_a = self.adj_neighbors
                if n_smooth and offsets_a is not None and neighbors_a is not None and len(neighbors_a) > 0:
                    counts_a = offsets_a[1:] - offsets_a[:-1]
                    rows_a = np.repeat(np.arange(len(delta), dtype=np.int32), counts_a)
                    deg_a = np.maximum(counts_a, 1).astype(np.float32)
                    for _ in range(n_smooth):
                        avg = np.column_stack([
                            np.bincount(rows_a, weights=delta[neighbors_a, c], minlength=len(delta)) / deg_a
                            for c in range(3)
                        ]).astype(np.float32)
                        delta = 0.35 * delta + 0.65 * avg
                        delta[hard_pin] = 0.0
                delta[hard_pin] = 0.0
                if not delta.any():
                    # On AnatomyPhys stop (commitUsd=True), the last live tick already
                    # updated pos_world; still return True if dirty so USD & deltas commit.
                    if brush.get("anatomyRelax") and brush.get("commitUsd") and self.dirty:
                        return True
                    return False
                self.pos_world += delta
                if self._gpu_ready:
                    self._wp_pos.assign(self.pos_world)
                self.dirty = True
                return True
            except Exception as exc:
                sys.stderr.write(f"AnatomyPhys relaxation failed: {exc}\n")
                return False
        is_new_stroke = bool(new_stroke or stroke_id != self.stroke_id)
        if is_new_stroke:
            self.sync_pos_from_gpu()
            hit_pos, hit_dist, hit_normal = _pick_surface(origin, ray_dir)
            if hit_pos is None and (abs(nx - prev_nx) > 1.0e-5 or abs(ny - prev_ny) > 1.0e-5):
                hit_pos, hit_dist, hit_normal = _pick_surface(prev_origin, prev_ray_dir)
            if hit_pos is None:
                self.stroke_id = stroke_id
                self.stroke_hit_pos = None
                return False
            self.push_undo()
            self.stroke_id = stroke_id
            self.stroke_hit_pos = hit_pos
            self.stroke_hit_depth = float(np.dot(hit_pos - origin, cam_fwd))
            radius = _world_radius_at_depth(self.stroke_hit_depth)
            self.stroke_start_world = self.pos_world.copy()
            self.vel_world.fill(0.0)
            if self._gpu_ready:
                self._wp_stroke_start.assign(self.stroke_start_world)
                self._wp_vel.zero_()

            # For Grab and Cloth Drag, capture initial stroke weights around hit_pos
            if tool == "grab":
                dists = np.linalg.norm(self.stroke_start_world - hit_pos[None, :], axis=1)
                t = np.clip(dists / radius, 0.0, 1.0)
                w = ((1.0 - t * t) ** 2 * strength).astype(np.float32)
                w[dists >= radius] = 0.0
                if backface_mask:
                    normals = _recompute_normals_cpu(self.stroke_start_world, self.tris)
                    bf_dir = _backface_ref_dir(hit_normal, self.stroke_start_world, hit_pos)
                    w[np.einsum("ij,j->i", normals, bf_dir) > 0.25] = 0.0
                self.stroke_brush_weights = w
                if self._gpu_ready:
                    self._wp_brush_w.assign(w)
            elif tool in ("clothDrag", "clothRelax", "clothInflate"):
                self.ensure_collider(stage, str(cfg.get("colliderQuery") or "__none__"))
                if self.use_proxy:
                    self._sync_proxy_from_fine()
                patch_mult = max(1.05, float(cfg.get("clothDragPinFalloff", 1.4)))
                patch_radius = radius * patch_mult
                if self._gpu_ready:
                    wp = self._wp
                    wp.launch(
                        ck.cloth_prepare_patch_kernel,
                        dim=self.n_sim,
                        inputs=[
                            self._wp_p_pos if self.use_proxy else self._wp_pos,
                            self._wp_p_mask if self.use_proxy else self._wp_mask,
                            self._wp_p_inv_mass if self.use_proxy else self._wp_inv_mass,
                            self._wp_p_brush_w if self.use_proxy else self._wp_brush_w,
                            wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                            float(radius),
                            float(patch_radius),
                        ],
                        device=self._dev,
                    )
                else:
                    self._prepare_cloth_patch_cpu(hit_pos, radius, patch_radius)

        if tool in ("grab", "clothDrag"):
            if self.stroke_hit_pos is None:
                return False
            # Intersect current & previous screen rays with the camera-aligned plane at stroke_hit_depth
            denom_cur = float(np.dot(ray_dir, cam_fwd))
            denom_prev = float(np.dot(prev_ray_dir, cam_fwd))
            if abs(denom_cur) < 1.0e-5 or abs(denom_prev) < 1.0e-5:
                return False
            cur_plane_pt = origin + ray_dir * (self.stroke_hit_depth / denom_cur)
            prev_plane_pt = prev_origin + prev_ray_dir * (self.stroke_hit_depth / denom_prev)
            step_delta = (cur_plane_pt - prev_plane_pt).astype(np.float32)
            total_delta = (cur_plane_pt - self.stroke_hit_pos).astype(np.float32)

            if tool == "grab":
                if self._gpu_ready:
                    wp = self._wp
                    wp.launch(
                        ck.brush_grab_kernel,
                        dim=self.n_verts,
                        inputs=[
                            self._wp_pos,
                            self._wp_stroke_start,
                            self._wp_mask,
                            self._wp_brush_w,
                            wp.vec3(float(total_delta[0]), float(total_delta[1]), float(total_delta[2])),
                        ],
                        device=self._dev,
                    )
                else:
                    m = np.clip(1.0 - self.mask, 0.0, 1.0)
                    w = self.stroke_brush_weights * m
                    self.pos_world = self.stroke_start_world + w[:, None] * total_delta[None, :]
                self.dirty = True
                return True

            # tool == "clothDrag"
            self._run_cloth_substeps(
                mode=0,
                total_delta=total_delta,
                drag_spring=min(0.65, max(0.1, 0.35 * strength)),
                inflate_amount=0.0,
                cfg=cfg,
                stage=stage,
            )
            self.dirty = True
            return True

        if tool in ("muscle", "fat", "bone", "cartilage", "skinStretch"):
            if self.stroke_hit_pos is None:
                return False
            # Click locks onto the anatomical compartment under the crosshair;
            # drag right/left previews the expected size change via the coloured
            # dots overlay, and mouse release (commitUsd) runs one clean VBD solve.
            commit_now = bool(brush.get("commitUsd", False))
            if is_new_stroke and not commit_now:
                self._anatomy_scrub_start_nx = nx
                self._anatomy_scrub_accum = 0.0
                self._anatomy_scrub_active = True
                # Lock the exact rest-space vertex under the clicked world-space hit
                d2_lock = np.einsum("ij,ij->i", self.pos_world - self.stroke_hit_pos[None, :], self.pos_world - self.stroke_hit_pos[None, :])
                self.stroke_hit_rest = self.anatomy_atlas.rest[int(d2_lock.argmin())].copy()
                return False
            if not commit_now:
                start_nx = getattr(self, "_anatomy_scrub_start_nx", nx)
                accum = float(np.clip((nx - start_nx) * 4.0 * strength, -1.5, 1.5))
                if invert:
                    accum = -accum
                self._anatomy_scrub_accum = accum
                inten_live = float(
                    brush.get("anatomyIntensity")
                    if brush.get("anatomyIntensity") is not None
                    else (cfg.get("anatomyIntensity", 1.0) if isinstance(cfg, dict) else 1.0)
                )
                self._anatomy_scrub_intensity = inten_live
                self._anatomy_scrub_delta_g = float(np.clip(accum * 0.22 * max(0.1, min(100.0, inten_live)), -1.2, 2.2))
                self._anatomy_scrub_gravity = float(
                    brush.get("anatomyGravity")
                    if brush.get("anatomyGravity") is not None
                    else (cfg.get("anatomyGravity", 0.65) if isinstance(cfg, dict) else 0.65)
                )
                self._anatomy_scrub_g_dir = (
                    (0.0, 0.0, -1.0) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0.0, -1.0, 0.0)
                )
                self._anatomy_scrub_active = True
                return False
            # On release (commitUsd): always recompute scrub_strength directly from
            # the release nx so coalesced/dropped mousemove events never zero out fast drags.
            start_nx = getattr(self, "_anatomy_scrub_start_nx", nx)
            accum_now = float(np.clip((nx - start_nx) * 4.0 * strength, -1.5, 1.5))
            if invert:
                accum_now = -accum_now
            prev_accum = float(getattr(self, "_anatomy_scrub_accum", 0.0))
            scrub_strength = accum_now if abs(accum_now) >= abs(prev_accum) else prev_accum
            self._anatomy_scrub_active = False
            self._anatomy_scrub_accum = 0.0
            if abs(scrub_strength) < 1e-3:
                return False
            locked_hit = getattr(self, "stroke_hit_rest", None)
            if locked_hit is None:
                locked_hit = self.stroke_hit_pos
            radius = _world_radius_at_depth(self.stroke_hit_depth)
            import anatomy_brush

            self.sync_pos_from_gpu()
            self.sync_mask_from_gpu()
            self._ensure_fine_adj()
            normals = _recompute_normals_cpu(self.pos_world, self.tris)
            gravity = (0, 0, -1) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0, -1, 0)
            sag_gravity = float(
                brush.get("anatomyGravity")
                if brush.get("anatomyGravity") is not None
                else (cfg.get("anatomyGravity", 0.65) if isinstance(cfg, dict) else 0.65)
            )
            anatomy_intensity = float(
                brush.get("anatomyIntensity")
                if brush.get("anatomyIntensity") is not None
                else (cfg.get("anatomyIntensity", 1.0) if isinstance(cfg, dict) else 1.0)
            )
            if tool in ("fat", "muscle", "skinStretch"):
                try:
                    self._prepare_anatomy_solver(cfg, stage, gravity, sag_gravity, force_refit=False)
                    if self.newton_tissue is not None:
                        if hasattr(self.newton_tissue, "set_external_collider"):
                            ext_col = self.ensure_anatomy_collider(stage, cfg)
                            col_margin = float(cfg.get("clothCollisionMargin", 0.002) if isinstance(cfg, dict) else 0.002)
                            self.newton_tissue.set_external_collider(ext_col, margin=min(max(col_margin, 0.001), 0.015))
                        self.newton_tissue.set_gravity_strength(sag_gravity)
                        if brush.get("skinTension") is not None:
                            self.newton_tissue.set_skin_tension(float(brush["skinTension"]))
                        mirror_on = bool(brush.get("mirror", False))
                        if tool == "fat":
                            new_skin = self.newton_tissue.paint_fat_and_solve(
                                locked_hit, radius, scrub_strength, intensity=anatomy_intensity, mirror=mirror_on, substeps=10
                            )
                        elif tool == "skinStretch":
                            new_skin = self.newton_tissue.paint_skin_stretch_and_solve(
                                locked_hit, radius, scrub_strength, intensity=anatomy_intensity, mirror=mirror_on, substeps=8
                            )
                        else:
                            new_skin = self.newton_tissue.paint_muscle_and_solve(
                                locked_hit, radius, scrub_strength, intensity=anatomy_intensity, mirror=mirror_on, substeps=10
                            )
                        mobility = np.clip(1.0 - self.mask, 0.0, 1.0)
                        if getattr(self.newton_tissue, "boundary_pin", None) is not None:
                            mobility = np.where(self.newton_tissue.boundary_pin, 0.0, mobility)
                        if self.anatomy_atlas.protection is not None:
                            mobility *= (1.0 - self.anatomy_atlas.protection) ** 2
                        if tool == "muscle" and self.anatomy_atlas.attachment_weights is not None and self.anatomy_atlas.attachment_weights.size > 0:
                            extent_m = float(np.max(self.anatomy_atlas.rest.max(axis=0) - self.anatomy_atlas.rest.min(axis=0)))
                            if extent_m > 0.6:
                                attach_free = np.clip(np.max(self.anatomy_atlas.attachment_weights, axis=1), 0.0, 1.0)
                                mobility *= attach_free ** 2 * (3.0 - 2.0 * attach_free)
                        delta = (new_skin - self.pos_world) * mobility[:, None]
                        if not np.isfinite(delta).all():
                            delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                        # Hard-pin only open seams and strict lip/eyelid contact rims during
                        # smoothing so the chin/lower-lip transition stays organic and smooth.
                        hard_pin = np.zeros(len(delta), dtype=bool)
                        if getattr(self.newton_tissue, "boundary_pin", None) is not None:
                            hard_pin |= self.newton_tissue.boundary_pin
                        if self.anatomy_atlas.protection is not None:
                            hard_pin |= self.anatomy_atlas.protection > 0.85
                        hard_pin |= self.mask > 0.95
                        offsets_a = self.adj_offsets
                        neighbors_a = self.adj_neighbors
                        if offsets_a is not None and neighbors_a is not None and len(neighbors_a) > 0:
                            counts_a = offsets_a[1:] - offsets_a[:-1]
                            rows_a = np.repeat(np.arange(len(delta), dtype=np.int32), counts_a)
                            deg_a = np.maximum(counts_a, 1).astype(np.float32)
                            n_smooth = 6 if getattr(self.newton_tissue, "_anatomical_muscle_mesh", None) is not None else 12
                            for _ in range(n_smooth):
                                avg = np.column_stack([
                                    np.bincount(rows_a, weights=delta[neighbors_a, c], minlength=len(delta)) / deg_a
                                    for c in range(3)
                                ]).astype(np.float32)
                                delta = 0.35 * delta + 0.65 * avg
                                delta[hard_pin] = 0.0
                        if not delta.any():
                            return False
                        self.pos_world += delta
                        if self._gpu_ready:
                            self._wp_pos.assign(self.pos_world)
                        self.dirty = True
                        return True
                except Exception as exc:
                    sys.stderr.write(f"Newton tissue solver unavailable, falling back: {exc}\n")
                    self.newton_tissue = None
            delta = anatomy_brush.displacement(
                tool, self.anatomy_atlas, self.pos_world, normals, locked_hit, radius,
                scrub_strength * anatomy_intensity, self.mask, None,
                adjacency=(self.adj_offsets, self.adj_neighbors),
                stroke_start=self.stroke_start_world, gravity=gravity, tris=self.tris,
                whole_compartment=True,
            )
            if not delta.any():
                return False
            self.pos_world += delta
            if self._gpu_ready:
                self._wp_pos.assign(self.pos_world)
            self.dirty = True
            return True

        # Surface-following brushes: raycast current cursor position on live mesh
        self.sync_pos_from_gpu()
        hit_pos, _, hit_normal = _pick_surface(origin, ray_dir)
        if hit_pos is None:
            return False
        radius = _world_radius_at_depth(float(np.dot(hit_pos - origin, cam_fwd)))
        bf_dir = _backface_ref_dir(hit_normal, self.pos_world, hit_pos)

        if tool in ("clothRelax", "clothInflate"):
            self.ensure_collider(stage, str(cfg.get("colliderQuery") or "__none__"))
            if self.use_proxy and new_stroke:
                self._sync_proxy_from_fine()
            patch_mult = max(1.05, float(cfg.get("clothDragPinFalloff", 1.4)))
            patch_radius = radius * patch_mult
            if self._gpu_ready:
                wp = self._wp
                wp.launch(
                    ck.cloth_prepare_patch_kernel,
                    dim=self.n_sim,
                    inputs=[
                        self._wp_p_pos if self.use_proxy else self._wp_pos,
                        self._wp_p_mask if self.use_proxy else self._wp_mask,
                        self._wp_p_inv_mass if self.use_proxy else self._wp_inv_mass,
                        self._wp_p_brush_w if self.use_proxy else self._wp_brush_w,
                        wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                        float(radius),
                        float(patch_radius),
                    ],
                    device=self._dev,
                )
            else:
                self._prepare_cloth_patch_cpu(hit_pos, radius, patch_radius)

            sign = -1.0 if invert else 1.0
            mode = 1 if tool == "clothRelax" else 2
            inflate_amt = sign * strength * radius * 0.14 if mode == 2 else 0.0
            self._run_cloth_substeps(
                mode=mode,
                total_delta=np.zeros(3, dtype=np.float32),
                drag_spring=0.0,
                inflate_amount=inflate_amt,
                cfg=cfg,
                stage=stage,
            )
            self.dirty = True
            return True

        if tool in ("mask", "unmask"):
            target_val = 0.0 if (tool == "unmask" or invert) else 1.0
            if self._gpu_ready:
                wp = self._wp
                self._recompute_normals_gpu()
                wp.launch(
                    ck.brush_mask_kernel,
                    dim=self.n_verts,
                    inputs=[
                        self._wp_pos,
                        self._wp_normals,
                        self._wp_mask,
                        wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                        wp.vec3(float(bf_dir[0]), float(bf_dir[1]), float(bf_dir[2])),
                        float(radius),
                        float(target_val),
                        float(strength),
                        0,
                    ],
                    device=self._dev,
                )
            else:
                dists = np.linalg.norm(self.pos_world - hit_pos[None, :], axis=1)
                t = np.clip(dists / radius, 0.0, 1.0)
                w = ((1.0 - t * t) ** 2).astype(np.float32)
                w[dists >= radius] = 0.0
                blend = np.clip(strength * w, 0.0, 1.0)
                self.mask = np.clip(self.mask + (target_val - self.mask) * blend, 0.0, 1.0)
            self.mask_dirty = True
            return True

        if tool == "inflate":
            sign = -1.0 if invert else 1.0
            amount = sign * strength * radius * 0.12
            if self._gpu_ready:
                wp = self._wp
                self._recompute_normals_gpu()
                wp.launch(
                    ck.brush_inflate_kernel,
                    dim=self.n_verts,
                    inputs=[
                        self._wp_pos,
                        self._wp_normals,
                        self._wp_mask,
                        wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                        wp.vec3(float(bf_dir[0]), float(bf_dir[1]), float(bf_dir[2])),
                        float(radius),
                        float(amount),
                        int(backface_mask),
                    ],
                    device=self._dev,
                )
            else:
                normals = _recompute_normals_cpu(self.pos_world, self.tris)
                dists = np.linalg.norm(self.pos_world - hit_pos[None, :], axis=1)
                t = np.clip(dists / radius, 0.0, 1.0)
                w = ((1.0 - t * t) ** 2 * np.clip(1.0 - self.mask, 0.0, 1.0)).astype(np.float32)
                w[dists >= radius] = 0.0
                self.pos_world = self.pos_world + normals * (amount * w[:, None])
            self.dirty = True
            return True

        if tool == "pinch":
            eff_str = -strength if invert else strength
            if self._gpu_ready:
                wp = self._wp
                self._recompute_normals_gpu()
                wp.launch(
                    ck.brush_pinch_kernel,
                    dim=self.n_verts,
                    inputs=[
                        self._wp_pos,
                        self._wp_normals,
                        self._wp_mask,
                        wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                        wp.vec3(float(bf_dir[0]), float(bf_dir[1]), float(bf_dir[2])),
                        float(radius),
                        float(eff_str),
                        int(backface_mask),
                    ],
                    device=self._dev,
                )
            else:
                diff = hit_pos[None, :] - self.pos_world
                dists = np.linalg.norm(diff, axis=1)
                t = np.clip(dists / radius, 0.0, 1.0)
                w = ((1.0 - t * t) ** 2 * np.clip(1.0 - self.mask, 0.0, 1.0)).astype(np.float32)
                w[dists >= radius] = 0.0
                step = np.clip(eff_str * w * 0.22, -0.45, 0.45)
                self.pos_world = self.pos_world + diff * step[:, None]
            self.dirty = True
            return True

        if tool == "flatten":
            # Compute local average plane origin & normal under brush
            dists = np.linalg.norm(self.pos_world - hit_pos[None, :], axis=1)
            inside = dists < radius
            if not np.any(inside):
                return False
            normals = _recompute_normals_cpu(self.pos_world, self.tris)
            plane_origin = self.pos_world[inside].mean(axis=0).astype(np.float32)
            pn = normals[inside].mean(axis=0).astype(np.float32)
            pnl = float(np.linalg.norm(pn))
            plane_normal = (pn / pnl) if pnl > 1.0e-7 else hit_normal
            if self._gpu_ready:
                wp = self._wp
                self._recompute_normals_gpu()
                wp.launch(
                    ck.brush_flatten_kernel,
                    dim=self.n_verts,
                    inputs=[
                        self._wp_pos,
                        self._wp_normals,
                        self._wp_mask,
                        wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                        wp.vec3(float(plane_origin[0]), float(plane_origin[1]), float(plane_origin[2])),
                        wp.vec3(float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2])),
                        wp.vec3(float(bf_dir[0]), float(bf_dir[1]), float(bf_dir[2])),
                        float(radius),
                        float(strength),
                        int(backface_mask),
                    ],
                    device=self._dev,
                )
            else:
                t = np.clip(dists / radius, 0.0, 1.0)
                w = ((1.0 - t * t) ** 2 * np.clip(1.0 - self.mask, 0.0, 1.0)).astype(np.float32)
                w[dists >= radius] = 0.0
                signed_d = np.einsum("ij,j->i", self.pos_world - plane_origin[None, :], plane_normal)
                blend = np.clip(strength * w * 0.45, 0.0, 0.95)
                self.pos_world = self.pos_world - (signed_d * blend)[:, None] * plane_normal[None, :]
            self.dirty = True
            return True

        if tool == "smooth":
            self._ensure_fine_adj()
            # Volume-preserving Taubin smooth (+lambda, -mu)
            lam = min(0.65, 0.45 * strength)
            mu = -min(0.68, 0.47 * strength)
            if self._gpu_ready:
                wp = self._wp
                self._recompute_normals_gpu()
                for _ in range(2):
                    wp.launch(
                        ck.brush_smooth_step_kernel,
                        dim=self.n_verts,
                        inputs=[
                            self._wp_pos,
                            self._wp_tmp_pos,
                            self._wp_normals,
                            self._wp_mask,
                            self._wp_adj_off,
                            self._wp_adj_nbr,
                            wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                            wp.vec3(float(bf_dir[0]), float(bf_dir[1]), float(bf_dir[2])),
                            float(radius),
                            float(lam),
                            int(backface_mask),
                        ],
                        device=self._dev,
                    )
                    wp.launch(
                        ck.brush_smooth_step_kernel,
                        dim=self.n_verts,
                        inputs=[
                            self._wp_tmp_pos,
                            self._wp_pos,
                            self._wp_normals,
                            self._wp_mask,
                            self._wp_adj_off,
                            self._wp_adj_nbr,
                            wp.vec3(float(hit_pos[0]), float(hit_pos[1]), float(hit_pos[2])),
                            wp.vec3(float(bf_dir[0]), float(bf_dir[1]), float(bf_dir[2])),
                            float(radius),
                            float(mu),
                            int(backface_mask),
                        ],
                        device=self._dev,
                    )
            else:
                dists = np.linalg.norm(self.pos_world - hit_pos[None, :], axis=1)
                t = np.clip(dists / radius, 0.0, 1.0)
                w = ((1.0 - t * t) ** 2 * np.clip(1.0 - self.mask, 0.0, 1.0)).astype(np.float32)
                w[dists >= radius] = 0.0
                active = np.flatnonzero(w > 0.0)
                for factor in (lam, mu, lam, mu):
                    nxt = self.pos_world.copy()
                    for vi in active.tolist():
                        s0 = int(self.adj_offsets[vi])
                        s1 = int(self.adj_offsets[vi + 1])
                        if s1 > s0:
                            avg = self.pos_world[self.adj_neighbors[s0:s1]].mean(axis=0)
                            nxt[vi] = self.pos_world[vi] + (avg - self.pos_world[vi]) * (factor * w[vi])
                    self.pos_world = nxt
            self.dirty = True
            return True

        return False

    def _prepare_cloth_patch_cpu(self, hit_pos: np.ndarray, brush_radius: float, patch_radius: float):
        pts = self.proxy_pos if self.use_proxy else self.pos_world
        msk = self.proxy_mask if self.use_proxy else self.mask
        dists = np.linalg.norm(pts - hit_pos[None, :], axis=1)
        unmasked = np.clip(1.0 - msk, 0.0, 1.0)
        tp = np.clip(dists / max(1.0e-6, patch_radius), 0.0, 1.0)
        pw = (1.0 - tp * tp) ** 2
        mob = np.where(dists <= patch_radius * 0.65, unmasked, unmasked * np.clip(pw * 4.0, 0.0, 1.0))
        mob[dists >= patch_radius] = 0.0
        tb = np.clip(dists / max(1.0e-6, brush_radius), 0.0, 1.0)
        bw = ((1.0 - tb * tb) ** 2) * unmasked
        bw[dists >= brush_radius] = 0.0
        self._cpu_inv_mass = mob.astype(np.float32)
        self._cpu_brush_w = bw.astype(np.float32)

    def _run_cloth_substeps(
        self,
        mode: int,
        total_delta: np.ndarray,
        drag_spring: float,
        inflate_amount: float,
        cfg: dict,
        stage,
    ):
        import cloth_kernels as ck
        from pxr import UsdGeom

        substeps = max(1, min(16, int(cfg.get("clothSubsteps", 4))))
        iterations = max(1, min(32, int(cfg.get("clothIterations", 8))))
        stretch_k = max(0.0, min(1.0, float(cfg.get("clothStretchStiffness", 0.95))))
        bend_k = max(0.0, min(1.0, float(cfg.get("clothBendStiffness", 0.35))))
        damping = max(0.0, min(0.95, float(cfg.get("clothDamping", 0.08))))
        gravity = float(cfg.get("clothGravity", 9.81))
        margin = max(0.0, float(cfg.get("clothCollisionMargin", 0.004)))
        friction = max(0.0, min(1.0, float(cfg.get("clothFriction", 0.35))))

        up_axis = UsdGeom.GetStageUpAxis(stage) if stage is not None else UsdGeom.Tokens.y
        sim_scale = max(1.0e-4, min(10000.0, float(cfg.get("clothSimScale", 1.0) or 1.0)))
        unit_scale = _effective_cloth_unit_scale(stage, self.world_mat, sim_scale)
        g_mag = gravity * unit_scale
        if up_axis == UsdGeom.Tokens.z:
            g_vec = (0.0, 0.0, -g_mag)
        else:
            g_vec = (0.0, -g_mag, 0.0)

        dt = (1.0 / 60.0) / float(substeps)
        sub_inflate = float(inflate_amount) / float(substeps)
        # Separate stretch & bend passes with strong SOR over-relaxation so woven cloth
        # resists rubbery stretching even on dense meshes.
        stretch_iters = max(72, iterations * 8) if stretch_k > 0.0 else 0
        bend_iters = max(2, iterations // 2) if bend_k > 0.0 else 0
        median_edge = float(np.median(self.edge_rest)) if self.edge_rest.size > 0 else 0.01 * unit_scale
        max_step = min(0.025 * unit_scale, max(median_edge * 0.65, 0.002 * unit_scale))
        brush_max_speed = 6.0 * unit_scale

        if self._gpu_ready:
            wp = self._wp
            s_pos = self._wp_p_pos if self.use_proxy else self._wp_pos
            s_prev = self._wp_p_prev_pos if self.use_proxy else self._wp_prev_pos
            s_start = self._wp_p_start if self.use_proxy else self._wp_stroke_start
            s_vel = self._wp_p_vel if self.use_proxy else self._wp_vel
            s_norm = self._wp_p_normals if self.use_proxy else self._wp_normals
            s_im = self._wp_p_inv_mass if self.use_proxy else self._wp_inv_mass
            s_bw = self._wp_p_brush_w if self.use_proxy else self._wp_brush_w
            n_s = self.n_sim
            if mode == 2:
                if self.use_proxy and self._wp_p_tris is not None and self._wp_p_tris.shape[0] >= 3:
                    s_norm.zero_()
                    wp.launch(
                        ck.accum_face_normals_kernel,
                        dim=int(self._wp_p_tris.shape[0] // 3),
                        inputs=[s_pos, self._wp_p_tris, s_norm],
                        device=self._dev,
                    )
                    wp.launch(ck.normalize_normals_kernel, dim=n_s, inputs=[s_norm], device=self._dev)
                elif not self.use_proxy:
                    self._recompute_normals_gpu()
            n_edges = int(self.edge_v0.size)
            n_bends = int(self.bend_v0.size)

            cloth_solver = str(cfg.get("clothSolver") or "style3d").strip().lower()
            if cloth_solver in ("style3d", "newton"):
                up_str = "Z" if up_axis == UsdGeom.Tokens.z else "Y"
                n_sig = (
                    cloth_solver,
                    round(stretch_k, 4),
                    round(bend_k, 4),
                    round(damping, 4),
                    round(unit_scale, 4),
                    int(iterations),
                    up_str,
                )
                if self._newton_brush_solver is None or self._newton_brush_sig != n_sig:
                    try:
                        import cloth_newton as cn

                        rest_pts = self.proxy_pos if self.use_proxy else self.pos_world
                        sim_tris = self._proxy["tris"] if (self.use_proxy and self._proxy is not None) else self.tris
                        # Interactive brushes always use Newton SolverVBD + strain-limiting for ~60 FPS
                        # responsiveness (global Style3D PCG is reserved for full-garment simulation).
                        self._newton_brush_solver = cn.NewtonClothSolver(
                            rest_pts,
                            sim_tris,
                            stretch_stiff=stretch_k,
                            bend_stiff=bend_k,
                            damping=damping,
                            air_drag=0.0,
                            unit_scale=unit_scale,
                            up_axis=up_str,
                            gravity_vec=g_vec,
                            iterations=iterations,
                            self_collision=False,
                            self_thickness=max(0.002, margin) * unit_scale,
                        )
                        self._newton_brush_sig = n_sig
                    except Exception:
                        self._newton_brush_solver = None
                        self._newton_brush_sig = None

                if self._newton_brush_solver is not None:
                    ns = self._newton_brush_solver
                    ns.set_positions_and_velocities(s_pos, s_vel)
                    ns.sync_mask_from_inv_mass(s_im)
                    col_id = self._wp_collider_mesh.id if self._wp_collider_mesh is not None else None
                    col_margin = float(margin * unit_scale)
                    col_qdist = float(max(0.15 * unit_scale, col_margin * 8.0))
                    for _ in range(substeps):
                        ns.step_brush(
                            dt,
                            mode=mode,
                            wp_stroke_start=s_start,
                            wp_normals=s_norm,
                            wp_brush_w=s_bw,
                            wp_inv_mass=s_im,
                            total_delta=total_delta,
                            drag_spring=drag_spring,
                            sub_inflate=sub_inflate,
                            g_vec=g_vec,
                            damping=damping,
                            max_speed=brush_max_speed,
                            collider_mesh_id=col_id,
                            margin=col_margin,
                            friction=friction,
                            max_query_dist=col_qdist,
                            wp_e0=self._wp_e0 if n_edges > 0 else None,
                            wp_e1=self._wp_e1 if n_edges > 0 else None,
                            wp_erest=self._wp_erest if n_edges > 0 else None,
                            wp_corr_sum=self._wp_corr_sum,
                            wp_corr_cnt=self._wp_corr_cnt,
                            max_step=max_step,
                            stretch_stiff=stretch_k,
                        )
                    wp.copy(s_pos, ns.get_positions_wp())
                    wp.copy(s_vel, ns.get_velocities_wp())
                    if self.use_proxy:
                        wp.launch(
                            ck.cloth_compute_proxy_rotations_kernel,
                            dim=self.n_sim,
                            inputs=[self._wp_p_start, self._wp_p_pos, self._wp_p_adj_off, self._wp_p_adj_nbr, self._wp_p_rot],
                            device=self._dev,
                        )
                        wp.launch(
                            ck.cloth_reconstruct_fine_kernel,
                            dim=self.n_verts,
                            inputs=[
                                self._wp_stroke_start,
                                self._wp_pos,
                                self._wp_mask,
                                self._wp_p_start,
                                self._wp_p_pos,
                                self._wp_p_rot,
                                self._wp_bind_idx,
                                self._wp_bind_w,
                            ],
                            device=self._dev,
                        )
                    return
            for _ in range(substeps):
                wp.launch(
                    ck.cloth_predict_kernel,
                    dim=n_s,
                    inputs=[
                        s_pos,
                        s_prev,
                        s_start,
                        s_vel,
                        s_norm,
                        s_im,
                        s_bw,
                        wp.vec3(float(total_delta[0]), float(total_delta[1]), float(total_delta[2])),
                        wp.vec3(g_vec[0], g_vec[1], g_vec[2]),
                        float(sub_inflate),
                        float(drag_spring),
                        float(dt),
                        float(damping),
                        int(mode),
                    ],
                    device=self._dev,
                )
                # 1. Dedicated inextensible structural stretch passes (no bend dilution)
                for _it in range(stretch_iters):
                    if n_edges > 0:
                        wp.launch(
                            ck.cloth_stretch_jacobi_kernel,
                            dim=n_edges,
                            inputs=[
                                s_pos,
                                s_im,
                                self._wp_e0,
                                self._wp_e1,
                                self._wp_erest,
                                self._wp_corr_sum,
                                self._wp_corr_cnt,
                                float(stretch_k),
                            ],
                            device=self._dev,
                        )
                        wp.launch(
                            ck.cloth_apply_jacobi_kernel,
                            dim=n_s,
                            inputs=[
                                s_pos,
                                self._wp_corr_sum,
                                self._wp_corr_cnt,
                                float(0.95),
                                float(max_step),
                            ],
                            device=self._dev,
                        )
                # 2. Separate bending hinge passes for crisp cloth folds
                for _it in range(bend_iters):
                    if n_bends > 0:
                        wp.launch(
                            ck.cloth_bend_jacobi_kernel,
                            dim=n_bends,
                            inputs=[
                                s_pos,
                                s_im,
                                self._wp_b0,
                                self._wp_b1,
                                self._wp_brest,
                                self._wp_corr_sum,
                                self._wp_corr_cnt,
                                float(bend_k),
                            ],
                            device=self._dev,
                        )
                        wp.launch(
                            ck.cloth_apply_jacobi_kernel,
                            dim=n_s,
                            inputs=[
                                s_pos,
                                self._wp_corr_sum,
                                self._wp_corr_cnt,
                                float(0.65),
                                float(max_step),
                            ],
                            device=self._dev,
                        )
                # 3. Final stretch cleanup + collider push-out
                for _it in range(6 if (n_edges > 0 and stretch_k > 0.0) else 0):
                    wp.launch(
                        ck.cloth_stretch_jacobi_kernel,
                        dim=n_edges,
                        inputs=[
                            s_pos,
                            s_im,
                            self._wp_e0,
                            self._wp_e1,
                            self._wp_erest,
                            self._wp_corr_sum,
                            self._wp_corr_cnt,
                            float(stretch_k),
                        ],
                        device=self._dev,
                    )
                    wp.launch(
                        ck.cloth_apply_jacobi_kernel,
                        dim=n_s,
                        inputs=[
                            s_pos,
                            self._wp_corr_sum,
                            self._wp_corr_cnt,
                            float(0.85),
                            float(max_step),
                        ],
                        device=self._dev,
                    )
                if self._wp_collider_mesh is not None:
                    wp.launch(
                        ck.cloth_collider_kernel,
                        dim=n_s,
                        inputs=[
                            s_pos,
                            s_prev,
                            s_im,
                            self._wp_collider_mesh.id,
                            float(margin * unit_scale),
                            float(friction),
                            float(max(0.15 * unit_scale, margin * unit_scale * 8.0)),
                        ],
                        device=self._dev,
                    )
                wp.launch(
                    ck.cloth_sim_update_vel_kernel,
                    dim=n_s,
                    inputs=[
                        s_pos,
                        s_prev,
                        s_vel,
                        s_im,
                        float(1.0 / max(1.0e-6, dt)),
                        float(damping),
                        float(brush_max_speed),
                    ],
                    device=self._dev,
                )
            # Reconstruct full-resolution fine vertices smoothly from proxy deformation
            if self.use_proxy:
                wp.launch(
                    ck.cloth_compute_proxy_rotations_kernel,
                    dim=self.n_sim,
                    inputs=[self._wp_p_start, self._wp_p_pos, self._wp_p_adj_off, self._wp_p_adj_nbr, self._wp_p_rot],
                    device=self._dev,
                )
                wp.launch(
                    ck.cloth_reconstruct_fine_kernel,
                    dim=self.n_verts,
                    inputs=[
                        self._wp_stroke_start,
                        self._wp_pos,
                        self._wp_mask,
                        self._wp_p_start,
                        self._wp_p_pos,
                        self._wp_p_rot,
                        self._wp_bind_idx,
                        self._wp_bind_w,
                    ],
                    device=self._dev,
                )
            return

        # CPU fallback XPBD cloth solver (separate stretch & bend passes)
        inv_m = self._cpu_inv_mass
        bw = self._cpu_brush_w
        g_arr = np.asarray(g_vec, dtype=np.float32)
        normals = _recompute_normals_cpu(self.pos_world, self.tris) if mode == 2 else None
        start_w = self.stroke_start_world if self.stroke_start_world is not None else self.pos_world
        for _ in range(substeps):
            prev_p = self.pos_world.copy()
            mobile = inv_m > 0.0
            self.vel_world[~mobile] = 0.0
            if mode == 0:
                self.vel_world[mobile] *= 0.2
                target = start_w[mobile] + total_delta[None, :]
                pull = (target - self.pos_world[mobile]) * np.clip(bw[mobile] * drag_spring, 0.0, 0.65)[:, None]
                self.pos_world[mobile] += self.vel_world[mobile] * dt + pull
            elif mode == 1:
                self.vel_world[mobile] *= max(0.0, 1.0 - damping)
                self.vel_world[mobile] += (dt * bw[mobile, None] * inv_m[mobile, None]) * g_arr[None, :]
                self.pos_world[mobile] += self.vel_world[mobile] * dt
            else:
                self.vel_world[mobile] *= 0.25
                self.pos_world[mobile] += self.vel_world[mobile] * dt + normals[mobile] * (sub_inflate * bw[mobile, None])

            def _cpu_pass(v0, v1, rest, k_val, omega):
                if v0.size == 0 or k_val <= 0.0:
                    return
                w0 = inv_m[v0]
                w1 = inv_m[v1]
                ws = w0 + w1
                act = ws > 1.0e-8
                if not np.any(act):
                    return
                i0 = v0[act]
                i1 = v1[act]
                diff = self.pos_world[i1] - self.pos_world[i0]
                dist = np.linalg.norm(diff, axis=1)
                ok = dist > 1.0e-8
                if not np.any(ok):
                    return
                i0, i1, diff, dist = i0[ok], i1[ok], diff[ok], dist[ok]
                err = dist - rest[act][ok]
                scale = k_val * err / ws[act][ok]
                n = diff / dist[:, None]
                corr = np.zeros_like(self.pos_world)
                cnt = np.zeros((self.n_verts,), dtype=np.int32)
                np.add.at(corr, i0, n * (scale * w0[act][ok])[:, None])
                np.add.at(corr, i1, -n * (scale * w1[act][ok])[:, None])
                np.add.at(cnt, i0, 1)
                np.add.at(cnt, i1, 1)
                has_c = cnt > 0
                if np.any(has_c):
                    self.pos_world[has_c] += (corr[has_c] / cnt[has_c, None]) * omega

            for _it in range(stretch_iters):
                _cpu_pass(self.edge_v0, self.edge_v1, self.edge_rest, stretch_k, 1.75)
            for _it in range(bend_iters):
                _cpu_pass(self.bend_v0, self.bend_v1, self.bend_rest, bend_k, 1.1)
            for _it in range(6 if stretch_k > 0.0 else 0):
                _cpu_pass(self.edge_v0, self.edge_v1, self.edge_rest, stretch_k, 1.75)

            self.vel_world[mobile] = ((self.pos_world[mobile] - prev_p[mobile]) / max(1.0e-6, dt)) * max(
                0.0, 1.0 - damping
            )


def _get_or_create_sessions(stage, cfg: dict, frame: float):
    """Get or initialize `CacheMeshSession`s for all target meshes on `stage` at `frame`."""
    from pxr import Usd, UsdGeom

    target_query = str(cfg.get("targetQuery") or "")
    target_prims = _collect_target_meshes(stage, target_query, make_editable=True)
    if not target_prims:
        return []

    layers = cfg.get("layers") if isinstance(cfg.get("layers"), list) else []
    active_layer_id = str(cfg.get("activeLayerId") or "")
    active_layer = next((l for l in layers if isinstance(l, dict) and l.get("id") == active_layer_id), None)
    if active_layer is None and layers:
        active_layer = layers[0]
        active_layer_id = str(active_layer.get("id") or "")

    eff_scale = 1.0
    if isinstance(active_layer, dict):
        w = float(active_layer.get("weight", 1.0))
        tw = compute_temporal_weight(frame, active_layer)
        if abs(w * tw) > 1.0e-4:
            eff_scale = w * tw
        elif abs(w) > 1.0e-4:
            eff_scale = w

    masks_map = cfg.get("maskWeights") if isinstance(cfg.get("maskWeights"), dict) else {}
    proxy_target = _cloth_proxy_target(cfg)
    skel_ctx = _build_skel_context(stage)
    sessions = []

    for prim in target_prims:
        pp = str(prim.GetPath())
        mesh = UsdGeom.Mesh(prim)
        pts_attr = mesh.GetPointsAttr()
        if not pts_attr:
            continue
        is_anim = len(pts_attr.GetTimeSamples()) > 0
        binding = skel_ctx.get(pp)
        is_skinned = (
            binding is not None
            and binding[0].HasJointInfluences()
            and not prim.GetCustomDataByKey(_CLOTH_SKIN_BAKED)
        )
        tc = Usd.TimeCode(frame) if (is_anim or is_skinned) else Usd.TimeCode.Default()
        sess_key = (id(stage), pp, round(frame, 4) if (is_anim or is_skinned) else None, active_layer_id)
        sess = _CACHE_SESSIONS.get(sess_key)
        if sess is not None and sess.proxy_target == proxy_target:
            _CACHE_SESSIONS.move_to_end(sess_key)
            sessions.append((prim, sess))
            continue

        if is_skinned:
            cur_local_np = _skinned_cloth_local_points(mesh, binding, tc)
            if cur_local_np is None or len(cur_local_np) == 0:
                continue
            cur_local_np = cur_local_np.copy()
        else:
            cur_pts = pts_attr.Get(tc)
            if not cur_pts or len(cur_pts) == 0:
                continue
            cur_local_np = np.asarray(cur_pts, dtype=np.float32).copy()
        n_verts = int(cur_local_np.shape[0])

        # Compute base_local_pts by subtracting the active layer's current contribution
        base_local_np = cur_local_np.copy()
        if isinstance(active_layer, dict) and active_layer.get("enabled", True):
            d_map = active_layer.get("deltas")
            if isinstance(d_map, dict) and pp in d_map:
                existing_d = decode_mesh_delta(d_map.get(pp), n_verts)
                if existing_d is not None:
                    w = float(active_layer.get("weight", 1.0))
                    tw = compute_temporal_weight(frame, active_layer) if is_anim else (
                        compute_temporal_weight(0.0, active_layer) or 1.0
                    )
                    base_local_np = np.ascontiguousarray(cur_local_np - (w * tw) * existing_d, dtype=np.float32)

        xform_cache = UsdGeom.XformCache(tc)
        world_mat = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float32)
        inv_world_mat = np.asarray(xform_cache.GetLocalToWorldTransform(prim).GetInverse(), dtype=np.float32)

        _, tris_np = _triangulate_mesh(mesh, tc, xform_cache, np)
        if tris_np is None or tris_np.size == 0:
            continue
        # Respect leftHanded USD mesh orientation so face/vertex normals always point outward
        orient = mesh.GetOrientationAttr().Get(tc)
        if orient == UsdGeom.Tokens.leftHanded:
            t2d = tris_np.reshape(-1, 3)[:, [0, 2, 1]]
            tris_np = np.ascontiguousarray(t2d.reshape(-1), dtype=np.int32)

        mask_np = decode_mesh_mask(masks_map.get(pp), n_verts)
        sess = CacheMeshSession(
            prim_path=pp,
            base_local_pts=base_local_np,
            cur_local_pts=cur_local_np,
            tris=tris_np,
            world_mat=world_mat,
            inv_world_mat=inv_world_mat,
            mask=mask_np,
            frame=frame,
            is_animated=is_anim,
            active_layer_id=active_layer_id,
            effective_layer_scale=eff_scale,
            proxy_target=proxy_target,
        )
        sess.mirror_rest_points = pts_attr.Get(Usd.TimeCode.Default())
        if is_skinned:
            sess.mirror_skin_binding = binding
            _, query = binding
            joints = query.GetJointOrder()
            from anatomy_brush import body_segments
            from anatomy_head_fit import FACE_JOINTS

            anatomy_joints = {name for start, end, _ in body_segments() for name in (start, end)}
            anatomy_joints.update(FACE_JOINTS)
            joint_leaves = [str(path).split("/")[-1].lower() for path in joints]
            if anatomy_joints.intersection(joint_leaves):
                skel_world = xform_cache.GetLocalToWorldTransform(query.GetPrim())
                sess.anatomy_joint_frames = {
                    name: np.asarray(transform * skel_world)
                    for name, transform in zip(joint_leaves, query.ComputeJointSkelTransforms(tc))
                    if name in anatomy_joints
                }
        _CACHE_SESSIONS[sess_key] = sess
        while len(_CACHE_SESSIONS) > _MAX_CACHE_SESSIONS:
            _CACHE_SESSIONS.popitem(last=False)
        sessions.append((prim, sess))

    return sessions


_ANATOMY_ACCESSORY_TOKENS = (
    "teeth",
    "saliva",
    "eyeleft",
    "eyeright",
    "eyeshell",
    "eyelash",
    "eyeedge",
    "cartilage_lod",
    "eyeball",
    "cornea",
    "lacrimal",
    "caruncle",
    "tongue",
)


def _is_anatomy_accessory_mesh(prim_path: str) -> bool:
    """Return True for MetaHuman ocular/dental accessory sub-meshes that are never
    skin envelopes for whole-body/head Z-Anatomy fitting or Surface Dots.
    """
    low = str(prim_path or "").lower()
    leaf = low.rsplit("/", 1)[-1]
    return any(tok in leaf for tok in _ANATOMY_ACCESSORY_TOKENS)


def _get_or_create_whole_human_session(stage, sessions, cfg: dict, frame: float):
    """Detect a coincident body + head MetaHuman pair in `sessions` and return a
    shared virtually-welded `CacheMeshSession` that solves across the neck seam
    and splits results cleanly back to both source USD prims.
    """
    if stage is None or len(sessions) < 2:
        return None
    layers = cfg.get("layers") if isinstance(cfg.get("layers"), list) else []
    active_layer_id = str(cfg.get("activeLayerId") or "")
    if layers and not any(isinstance(layer, dict) and layer.get("id") == active_layer_id for layer in layers):
        active_layer_id = str(layers[0].get("id") or "")
    proxy_target = _cloth_proxy_target(cfg)

    paths_set = {sess.prim_path for _, sess in sessions}
    sess_by_path = {sess.prim_path: (prim, sess) for prim, sess in sessions}
    req_frame = round(frame, 4)
    for (sid, b_path, h_path, cached_frame, lid), host in reversed(_WHOLE_HUMAN_SESSIONS.items()):
        if sid == id(stage) and lid == active_layer_id and b_path in paths_set and h_path in paths_set:
            if cached_frame is None or cached_frame == req_frame:
                if host.proxy_target == proxy_target:
                    host._part_pairs = [sess_by_path[b_path], sess_by_path[h_path]]
                    return host

    # Rebind an existing fitted whole-human session when ovrtx_worker compiles a fresh
    # stage object for the exact same character (e.g. RT/PT switch, light/material edit,
    # or fast delta refresh) so we never discard the fitted NewtonTissueSession or wipe
    # Apply All muscle/fat edits and incur a ~30s Z-Anatomy refit!
    for old_key, host in list(reversed(_WHOLE_HUMAN_SESSIONS.items())):
        _old_sid, b_path, h_path, cached_frame, lid = old_key
        if lid != active_layer_id or b_path not in paths_set or h_path not in paths_set:
            continue
        if cached_frame is not None and cached_frame != req_frame:
            continue
        if host.proxy_target != proxy_target or getattr(host, "newton_tissue", None) is None:
            continue
        b_prim_new, b_sess_new = sess_by_path[b_path]
        h_prim_new, h_sess_new = sess_by_path[h_path]
        old_sig = getattr(host, "_part_rest_sig", None)
        new_sig = (
            len(b_sess_new.base_local_pts),
            len(h_sess_new.base_local_pts),
            tuple(np.round(b_sess_new.base_local_pts.min(axis=0), 4)),
            tuple(np.round(b_sess_new.base_local_pts.max(axis=0), 4)),
            tuple(np.round(h_sess_new.base_local_pts.min(axis=0), 4)),
            tuple(np.round(h_sess_new.base_local_pts.max(axis=0), 4)),
        )
        if old_sig == new_sig:
            _WHOLE_HUMAN_SESSIONS.pop(old_key, None)
            host._part_pairs = [(b_prim_new, b_sess_new), (h_prim_new, h_sess_new)]
            new_key = (id(stage), b_path, h_path, cached_frame, lid)
            _WHOLE_HUMAN_SESSIONS[new_key] = host
            return host

    body_pair = None
    head_pair = None
    # Sort largest vertex count first and skip MetaHuman ocular/dental accessories so
    # body_lod0_mesh_0 + head_lod0_mesh_0 are paired without polluting teeth/eyes with atlases.
    candidates = [
        (prim, sess)
        for prim, sess in sessions
        if not _is_anatomy_accessory_mesh(sess.prim_path) and len(sess.base_local_pts) >= 1000
    ]
    candidates.sort(key=lambda ps: len(ps[1].base_local_pts), reverse=True)
    for prim, sess in candidates:
        if body_pair is not None and head_pair is not None:
            break
        atlas = sess._ensure_anatomy_atlas(stage)
        if atlas is None:
            continue
        if getattr(atlas, "is_body", False) and body_pair is None:
            body_pair = (prim, sess, atlas)
        elif not getattr(atlas, "is_body", False) and head_pair is None:
            head_pair = (prim, sess, atlas)
    if body_pair is None or head_pair is None:
        return None

    b_prim, b_sess, b_atlas = body_pair
    h_prim, h_sess, h_atlas = head_pair
    from whole_human_weld import build_welded_mesh_map, build_whole_human_atlas

    weld = build_welded_mesh_map(b_atlas.rest, b_sess.tris, h_atlas.rest, h_sess.tris)
    if weld is None:
        return None

    whole_atlas = build_whole_human_atlas(weld, b_atlas, h_atlas)
    b_sess.sync_pos_from_gpu()
    h_sess.sync_pos_from_gpu()
    b_sess.sync_mask_from_gpu()
    h_sess.sync_mask_from_gpu()
    cur_world = weld.merge(b_sess.pos_world, h_sess.pos_world).astype(np.float32)
    cur_mask = weld.merge(b_sess.mask, h_sess.mask).astype(np.float32)
    eye4 = np.eye(4, dtype=np.float32)
    composite_path = f"{b_sess.prim_path}+{h_sess.prim_path}"
    host = CacheMeshSession(
        prim_path=composite_path,
        base_local_pts=weld.welded_rest.copy(),
        cur_local_pts=cur_world,
        tris=weld.welded_tris.ravel().astype(np.int32),
        world_mat=eye4,
        inv_world_mat=eye4,
        mask=cur_mask,
        frame=frame,
        is_animated=bool(b_sess.is_animated or h_sess.is_animated),
        active_layer_id=active_layer_id,
        effective_layer_scale=b_sess.effective_layer_scale,
        proxy_target=proxy_target,
    )
    host.anatomy_atlas = whole_atlas
    host.anatomy_joint_frames = whole_atlas.joint_frames
    host._weld_map = weld
    host._part_pairs = [(b_prim, b_sess), (h_prim, h_sess)]
    host._part_paths = (b_sess.prim_path, h_sess.prim_path)
    host._part_rest_sig = (
        len(b_sess.base_local_pts),
        len(h_sess.base_local_pts),
        tuple(np.round(b_sess.base_local_pts.min(axis=0), 4)),
        tuple(np.round(b_sess.base_local_pts.max(axis=0), 4)),
        tuple(np.round(h_sess.base_local_pts.min(axis=0), 4)),
        tuple(np.round(h_sess.base_local_pts.max(axis=0), 4)),
    )
    frame_key = round(frame, 4) if (host.is_animated or getattr(b_sess, "mirror_skin_binding", None) is not None) else None
    key = (id(stage), b_sess.prim_path, h_sess.prim_path, frame_key, active_layer_id)
    _WHOLE_HUMAN_SESSIONS[key] = host
    while len(_WHOLE_HUMAN_SESSIONS) > _MAX_CACHE_SESSIONS:
        _WHOLE_HUMAN_SESSIONS.popitem(last=False)
    return host


def _sync_whole_human_to_parts(host) -> None:
    """Split welded whole-human world positions (and wrinkle strain) back to body & head sessions."""
    host.sync_pos_from_gpu()
    weld = host._weld_map
    body_w, head_w = weld.split(host.pos_world)
    (_, b_sess), (_, h_sess) = host._part_pairs
    b_sess.pos_world[:] = body_w.astype(np.float32)
    b_sess.sync_pos_to_gpu()
    b_sess.dirty = True
    h_sess.pos_world[:] = head_w.astype(np.float32)
    h_sess.sync_pos_to_gpu()
    h_sess.dirty = True
    nt = getattr(host, "newton_tissue", None)
    strain = getattr(nt, "skin_compression_strain", None) if nt is not None else None
    if strain is not None and len(strain) == weld.n_welded:
        b_st, h_st = weld.split(strain)
        b_sess._welded_strain = b_st.astype(np.float32)
        h_sess._welded_strain = h_st.astype(np.float32)


def prepared_anatomy_sessions(stage, cfg: dict, frame: float):
    """Return only anatomy prepared for the active sculpt target and frame."""
    if stage is None or not isinstance(cfg, dict):
        return []
    layers = cfg.get("layers") if isinstance(cfg.get("layers"), list) else []
    active_layer_id = str(cfg.get("activeLayerId") or "")
    if layers and not any(isinstance(layer, dict) and layer.get("id") == active_layer_id for layer in layers):
        active_layer_id = str(layers[0].get("id") or "")
    target = str(cfg.get("targetQuery") or "")
    frame_key = round(frame, 4)
    proxy_target = _cloth_proxy_target(cfg)
    result = []
    covered_paths = set()
    for (stage_id, b_path, h_path, cached_frame, layer_id), host in reversed(_WHOLE_HUMAN_SESSIONS.items()):
        if (
            stage_id == id(stage)
            and layer_id == active_layer_id
            and (cached_frame is None or cached_frame == frame_key)
            and _mesh_query_matches(b_path, target)
            and _mesh_query_matches(h_path, target)
            and host.proxy_target == proxy_target
            and getattr(host, "anatomy_atlas", None) is not None
        ):
            result.append(host)
            covered_paths.add(b_path)
            covered_paths.add(h_path)
    for (stage_id, path, cached_frame, layer_id), session in reversed(_CACHE_SESSIONS.items()):
        if (
            path not in covered_paths
            and not _is_anatomy_accessory_mesh(path)
            and not getattr(session, "_anatomy_prepare_failed", False)
            and stage_id == id(stage)
            and layer_id == active_layer_id
            and (cached_frame is None or cached_frame == frame_key)
            and _mesh_query_matches(path, target)
            and session.proxy_target == proxy_target
            and getattr(session, "anatomy_atlas", None) is not None
        ):
            result.append(session)
    # If at least one session has a fitted newton_tissue solver, prefer only fitted
    # sessions so unfitted background/garment meshes don't trigger fallback errors.
    fitted_only = [s for s in result if getattr(s, "newton_tissue", None) is not None]
    return fitted_only if fitted_only else result


def export_anatomy_fits(stage, cfg, frame):
    from anatomy_fit_cache import encode
    result = {}
    for session in prepared_anatomy_sessions(stage, cfg, frame):
        tissue = getattr(session, "newton_tissue", None)
        key = getattr(session, "_anatomy_fit_key", None)
        if tissue is None or key is None or (cfg.get("ecorchePath") and not tissue._has_external_ecorche):
            continue
        record = getattr(session, "_loaded_anatomy_fit", None)
        if record is None:
            record = encode(tissue, key)
            session._loaded_anatomy_fit = record
        result[session.prim_path] = record
    return result


def restore_anatomy_fits(stage, cfg, frame):
    """Hydrate matching saved fits once per viewport mesh session."""
    from pxr import UsdGeom
    records = cfg.get("anatomyFits") or {}
    if not records:
        return
    gravity = (0, 0, -1) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0, -1, 0)
    sessions = _get_or_create_sessions(stage, cfg, frame)
    restored_paths = set()
    if len(sessions) >= 2:
        whole = _get_or_create_whole_human_session(stage, sessions, cfg, frame)
        if whole is not None and isinstance(records.get(whole.prim_path), dict):
            record = records.get(whole.prim_path)
            signature = (record.get("fingerprint"), cfg.get("ecorchePath"),
                         tuple(cfg.get("ecorcheOffset") or (0., 0., 0.)),
                         tuple(cfg.get("ecorcheScale") or (1., 1., 1.)))
            if getattr(whole, "_anatomy_restore_attempt", None) != signature:
                whole._anatomy_restore_attempt = signature
                try:
                    whole._prepare_anatomy_solver(cfg, stage, gravity, float(cfg.get("anatomyGravity", .65)), cached_only=True)
                except Exception as exc:
                    sys.stderr.write(f"Saved whole-human anatomy fit unavailable: {exc}\n")
            restored_paths.update(getattr(whole, "_part_paths", ()))
    for _, session in sessions:
        if session.prim_path in restored_paths:
            continue
        record = records.get(session.prim_path)
        if not isinstance(record, dict):
            continue
        signature = (record.get("fingerprint"), cfg.get("ecorchePath"),
                     tuple(cfg.get("ecorcheOffset") or (0., 0., 0.)),
                     tuple(cfg.get("ecorcheScale") or (1., 1., 1.)))
        if getattr(session, "_anatomy_restore_attempt", None) == signature:
            continue
        session._anatomy_restore_attempt = signature
        try:
            session._prepare_anatomy_solver(cfg, stage, gravity, float(cfg.get("anatomyGravity", .65)), cached_only=True)
        except Exception as exc:
            sys.stderr.write(f"Saved anatomy fit unavailable: {exc}\n")


def step_cache_brush(
    stage,
    cfg: dict,
    brush: dict,
    cam_basis: dict,
    frame: float = 0.0,
    write_usd: bool = True,
    return_gpu: bool = False,
):
    """Execute one interactive sculpt/cloth brush step on `stage` and return `[(prim_path, pts)]`."""
    from pxr import Sdf, Usd, UsdGeom, Vt

    sessions = _get_or_create_sessions(stage, cfg, frame)
    if not (brush.get("anatomyRelax") and not brush.get("commitUsd")):
        for _, session in sessions:
            session._anatomy_live_synced = False
        for host in _WHOLE_HUMAN_SESSIONS.values():
            host._anatomy_live_synced = False
    if not sessions:
        return []

    updates = []
    if brush.get("undoStroke"):
        for prim, sess in sessions:
            if sess.undo_stroke():
                pts_out = sess.get_local_points(return_gpu=return_gpu)
                if write_usd:
                    local_np = pts_out.numpy() if hasattr(pts_out, "numpy") else pts_out
                    tc = Usd.TimeCode(sess.frame) if sess.is_animated else Usd.TimeCode.Default()
                    UsdGeom.Mesh(prim).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local_np), tc)
                    nt = getattr(sess, "newton_tissue", None)
                    strain = getattr(nt, "skin_compression_strain", None) if nt is not None else None
                    if strain is not None and len(strain) == len(local_np):
                        pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                            "sublayerWrinkleStrain",
                            Sdf.ValueTypeNames.FloatArray,
                            UsdGeom.Tokens.vertex,
                        )
                        pv.Set(Vt.FloatArray.FromNumpy(np.asarray(strain, dtype=np.float32)), tc)
                updates.append((sess.prim_path, pts_out))
        return updates

    if brush.get("clearMask"):
        for _prim, sess in sessions:
            sess.clear_mask()
        return updates

    if brush.get("invertMask"):
        for _prim, sess in sessions:
            sess.invert_mask()
        return updates

    if brush.get("commitOnly"):
        for prim, sess in sessions:
            if sess.dirty:
                pts_out = sess.get_local_points(return_gpu=return_gpu)
                if write_usd:
                    local_np = pts_out.numpy() if hasattr(pts_out, "numpy") else pts_out
                    tc = Usd.TimeCode(sess.frame) if sess.is_animated else Usd.TimeCode.Default()
                    UsdGeom.Mesh(prim).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local_np), tc)
                    nt = getattr(sess, "newton_tissue", None)
                    strain = getattr(nt, "skin_compression_strain", None) if nt is not None else None
                    if strain is not None and len(strain) == len(local_np):
                        pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                            "sublayerWrinkleStrain",
                            Sdf.ValueTypeNames.FloatArray,
                            UsdGeom.Tokens.vertex,
                        )
                        pv.Set(Vt.FloatArray.FromNumpy(np.asarray(strain, dtype=np.float32)), tc)
                updates.append((sess.prim_path, pts_out))
        return updates

    def _emit_session_update(prim, sess):
        pts_out = sess.get_local_points(return_gpu=return_gpu)
        if write_usd:
            local_np = pts_out.numpy() if hasattr(pts_out, "numpy") else pts_out
            tc = Usd.TimeCode(sess.frame) if sess.is_animated else Usd.TimeCode.Default()
            UsdGeom.Mesh(prim).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local_np), tc)
            strain = getattr(sess, "_welded_strain", None)
            if strain is None:
                nt = getattr(sess, "newton_tissue", None)
                strain = getattr(nt, "skin_compression_strain", None) if nt is not None else None
            if strain is not None and len(strain) == len(local_np):
                pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "sublayerWrinkleStrain",
                    Sdf.ValueTypeNames.FloatArray,
                    UsdGeom.Tokens.vertex,
                )
                pv.Set(Vt.FloatArray.FromNumpy(np.asarray(strain, dtype=np.float32)), tc)
        updates.append((sess.prim_path, pts_out))

    dot_action = brush.get("dotAction")
    if dot_action or str(brush.get("tool", "")) == "dots":
        from surface_dots import SurfaceDotManager, ray_from_screen, raycast_surface_bary

        action = str(dot_action or "")
        # Route through whole-human welded session when body + head MetaHuman pair exists
        whole = _get_or_create_whole_human_session(stage, sessions, cfg, frame) if len(sessions) >= 2 else None
        dot_targets = []  # list of (is_whole, prim_or_None, sess)
        handled_dot_paths = set()
        if whole is not None:
            dot_targets.append((True, None, whole))
            handled_dot_paths.update(getattr(whole, "_part_paths", ()))
        for prim, sess in sessions:
            if sess.prim_path not in handled_dot_paths and not _is_anatomy_accessory_mesh(sess.prim_path):
                dot_targets.append((False, prim, sess))

        def _get_mgr(sess):
            mgr = getattr(sess, "dot_manager", None)
            if mgr is None:
                mgr = SurfaceDotManager()
                sess.dot_manager = mgr
            return mgr

        def _sync_target_from_parts(is_whole, sess):
            if is_whole:
                (_, b_s), (_, h_s) = sess._part_pairs
                b_s.sync_pos_from_gpu(); h_s.sync_pos_from_gpu()
                b_s.sync_mask_from_gpu(); h_s.sync_mask_from_gpu()
                sess.pos_world[:] = sess._weld_map.merge(b_s.pos_world, h_s.pos_world).astype(np.float32)
                sess.mask[:] = sess._weld_map.merge(b_s.mask, h_s.mask).astype(np.float32)
            else:
                sess.sync_pos_from_gpu()
                sess.sync_mask_from_gpu()

        def _emit_target(is_whole, prim, sess):
            sess.sync_pos_to_gpu()
            sess.dirty = True
            if is_whole:
                _sync_whole_human_to_parts(sess)
                for part_prim, part_sess in sess._part_pairs:
                    _emit_session_update(part_prim, part_sess)
            else:
                _emit_session_update(prim, sess)

        if action == "clear":
            for _is_w, _p, s in dot_targets:
                mgr = getattr(s, "dot_manager", None)
                if mgr is not None:
                    mgr.clear_dots()
            return updates

        if action == "remove":
            dot_id = str(brush.get("dotId") or "")
            mirror_d = bool(brush.get("mirror", True))
            if dot_id:
                for _is_w, _p, s in dot_targets:
                    mgr = getattr(s, "dot_manager", None)
                    if mgr is not None and dot_id in mgr.dots:
                        mgr.remove_dot(dot_id, mirror=mirror_d)
                        break
            return updates

        if action == "togglePin":
            dot_id = str(brush.get("dotId") or "")
            mirror_d = bool(brush.get("mirror", True))
            if dot_id:
                for _is_w, _p, s in dot_targets:
                    mgr = getattr(s, "dot_manager", None)
                    if mgr is not None and dot_id in mgr.dots:
                        mgr.toggle_pin(dot_id, mirror=mirror_d)
                        break
            return updates

        if action == "facePreset":
            restore_anatomy_fits(stage, cfg, frame)
            # Prefer whole-human session, otherwise session with facial joints or highest-up mesh
            chosen = None
            up_axis = str(UsdGeom.GetStageUpAxis(stage) or "Y").upper()
            for item in dot_targets:
                is_w, _p, s = item
                if is_w:
                    chosen = item
                    break
                jf = getattr(s, "anatomy_joint_frames", None) or {}
                if any("facial_" in str(k).lower() for k in jf.keys()):
                    chosen = item
                    break
            if chosen is None and dot_targets:
                chosen = dot_targets[0]
            if chosen is not None:
                is_w, _p, s = chosen
                _sync_target_from_parts(is_w, s)
                s._ensure_anatomy_atlas(stage)
                mgr = _get_mgr(s)
                jf = getattr(s, "anatomy_joint_frames", None) or {}
                mgr.seed_face_preset(s.pos_world, s.tris, jf, up_axis=up_axis, anatomy_atlas=s.anatomy_atlas)
            return updates

        if action == "add":
            restore_anatomy_fits(stage, cfg, frame)
            nx = float(brush.get("nx", 0.5))
            ny = float(brush.get("ny", 0.5))
            mirror_d = bool(brush.get("mirror", False))
            label_d = str(brush.get("label") or "")
            origin, ray_dir = ray_from_screen(nx, ny, cam_basis)
            best_hit = None
            best_target = None
            best_dist = float("inf")
            for item in dot_targets:
                is_w, _p, s = item
                _sync_target_from_parts(is_w, s)
                tris_2d = np.asarray(s.tris, dtype=np.int32).reshape(-1, 3)
                hit = raycast_surface_bary(origin, ray_dir, s.pos_world, tris_2d)
                if hit is not None and hit[3] < best_dist:
                    best_dist = hit[3]
                    best_hit = hit
                    best_target = item
            if best_hit is not None and best_target is not None:
                _is_w, _p, s = best_target
                s._ensure_anatomy_atlas(stage)
                mgr = _get_mgr(s)
                tris_2d = np.asarray(s.tris, dtype=np.int32).reshape(-1, 3)
                x_mid = mgr.estimate_x_mid(s.pos_world)
                mgr.add_dot_bary(
                    best_hit[0],
                    best_hit[1],
                    s.pos_world,
                    tris_2d,
                    mirror=mirror_d,
                    x_mid=x_mid,
                    label=label_d,
                )
            return updates

        if action == "dragStart":
            restore_anatomy_fits(stage, cfg, frame)
            dot_id = str(brush.get("dotId") or "")
            sim_scale = max(1.0e-4, min(10000.0, float(cfg.get("clothSimScale", 1.0) or 1.0)))
            gravity = (0.0, 0.0, -1.0) if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z else (0.0, -1.0, 0.0)
            elem = str(brush.get("tool") or "skinStretch")
            d_mode = str(brush.get("dotMode") or "transform")
            anat_intensity = float(
                brush.get("anatomyIntensity")
                if brush.get("anatomyIntensity") is not None
                else (cfg.get("anatomyIntensity", 1.0) if isinstance(cfg, dict) else 1.0)
            )
            n_sub = max(1, min(32, int(brush.get("simSubsteps") or 8)))
            for is_w, _p, s in dot_targets:
                mgr = getattr(s, "dot_manager", None)
                if mgr is not None and dot_id in mgr.dots:
                    _sync_target_from_parts(is_w, s)
                    # Push Undo on both welded host and underlying source parts
                    s.push_undo()
                    if is_w:
                        for _pp, ps in s._part_pairs:
                            ps.push_undo()
                    unit_scale = _effective_cloth_unit_scale(stage, s.world_mat, sim_scale)
                    rad_w = max(1.0e-4, float(brush.get("radius", 0.08)) * unit_scale)
                    anat_constrain = bool(brush.get("anatomyConstrain", True))
                    atlas = s._ensure_anatomy_atlas(stage)
                    nt = getattr(s, "newton_tissue", None)
                    if nt is not None:
                        if brush.get("anatomyGravity") is not None:
                            nt.set_gravity_strength(float(brush["anatomyGravity"]))
                        if brush.get("skinTension") is not None:
                            nt.set_skin_tension(float(brush["skinTension"]))
                    ecorche_bodies = getattr(nt, "ecorche_bodies", None) if nt is not None else None
                    mgr.begin_drag(
                        dot_id,
                        s.pos_world,
                        s.tris,
                        cam_basis,
                        radius=rad_w,
                        mirror=bool(brush.get("mirror", False)),
                        strength=float(brush.get("strength", 1.0)),
                        mask=s.mask,
                        boundary_pin=getattr(s, "boundary_pin", None),
                        anatomy_atlas=atlas,
                        ecorche_bodies=ecorche_bodies,
                        anatomy_constrain=anat_constrain,
                        element=elem,
                        mode=d_mode,
                        intensity=anat_intensity,
                        start_nx=float(brush.get("nx", 0.5)),
                        start_ny=float(brush.get("ny", 0.5)),
                        newton_tissue=nt,
                        gravity_dir=gravity,
                        sim_substeps=n_sub,
                    )
                    break
            return updates

        if action == "dragMove":
            dot_id = str(brush.get("dotId") or "")
            nx = float(brush.get("nx", 0.5))
            ny = float(brush.get("ny", 0.5))
            along_normal = bool(brush.get("alongNormal") or brush.get("invert"))
            for is_w, prim, s in dot_targets:
                mgr = getattr(s, "dot_manager", None)
                if mgr is not None and mgr._active_drag is not None and (not dot_id or mgr._active_drag.dot_id == dot_id):
                    if mgr.update_drag_screen(nx, ny, cam_basis, s.pos_world, along_normal=along_normal, final=False):
                        _emit_target(is_w, prim, s)
                    break
            return updates

        if action == "dragEnd":
            dot_id = str(brush.get("dotId") or "")
            for is_w, prim, s in dot_targets:
                mgr = getattr(s, "dot_manager", None)
                if mgr is not None and mgr._active_drag is not None and (not dot_id or mgr._active_drag.dot_id == dot_id):
                    if not brush.get("commitOnly") and brush.get("nx") is not None and brush.get("ny") is not None:
                        along_normal = bool(brush.get("alongNormal") or brush.get("invert"))
                        mgr.update_drag_screen(
                            float(brush["nx"]),
                            float(brush["ny"]),
                            cam_basis,
                            s.pos_world,
                            along_normal=along_normal,
                            final=True,
                        )
                    mgr.end_drag()
                    _emit_target(is_w, prim, s)
                    break
            return updates

        return updates

    anatomy_all = any(brush.get(flag) for flag in ("anatomyRelax", "anatomyGlobal", "anatomyPrepare", "anatomyReset"))
    is_anatomy_op = anatomy_all or (str(brush.get("tool", "")) in ("muscle", "fat", "bone", "cartilage", "skinStretch"))
    handled_paths = set()
    if is_anatomy_op and len(sessions) >= 2:
        whole = _get_or_create_whole_human_session(stage, sessions, cfg, frame)
        if whole is not None:
            handled_paths.update(getattr(whole, "_part_paths", ()))
            continuous_live = bool(brush.get("anatomyRelax") and not brush.get("commitUsd"))
            if not continuous_live or not getattr(whole, "_anatomy_live_synced", False):
                (_, b_s), (_, h_s) = whole._part_pairs
                b_s.sync_pos_from_gpu(); h_s.sync_pos_from_gpu()
                b_s.sync_mask_from_gpu(); h_s.sync_mask_from_gpu()
                whole.pos_world[:] = whole._weld_map.merge(b_s.pos_world, h_s.pos_world).astype(np.float32)
                whole.mask[:] = whole._weld_map.merge(b_s.mask, h_s.mask).astype(np.float32)
                whole.sync_pos_to_gpu()
                if whole._gpu_ready and whole._wp_mask is not None:
                    whole._wp_mask.assign(whole.mask)
            mirror_w = brush.get("mirror") and not anatomy_all and not str(brush.get("tool", "")).startswith("cloth")
            apply_w = whole.apply_mirrored_brush if mirror_w else whole.apply_brush
            changed_w = apply_w(brush, cam_basis, cfg, stage)
            if changed_w and not str(brush.get("tool", "")).endswith("mask"):
                _sync_whole_human_to_parts(whole)
                for part_prim, part_sess in whole._part_pairs:
                    _emit_session_update(part_prim, part_sess)

    for prim, sess in sessions:
        if sess.prim_path in handled_paths:
            continue
        if is_anatomy_op and _is_anatomy_accessory_mesh(sess.prim_path):
            continue
        mirror = brush.get("mirror") and not anatomy_all and not str(brush.get("tool", "")).startswith("cloth")
        apply = sess.apply_mirrored_brush if mirror else sess.apply_brush
        changed = apply(brush, cam_basis, cfg, stage)
        if changed and not str(brush.get("tool", "")).endswith("mask"):
            _emit_session_update(prim, sess)
    return updates


def export_session_cache_deltas(stage, cfg: dict, frame: float = 0.0):
    """Export encoded sparse deltas for the active layer and masks from live sessions."""
    sessions = _get_or_create_sessions(stage, cfg, frame)
    deltas_out = {}
    masks_out = {}
    active_layer_id = str(cfg.get("activeLayerId") or "")
    for _prim, sess in sessions:
        if sess.active_layer_id:
            active_layer_id = sess.active_layer_id
        local_np = sess.get_local_points(return_gpu=False)
        scale = sess.effective_layer_scale if abs(sess.effective_layer_scale) > 1.0e-4 else 1.0
        delta_np = (local_np - sess.base_local_pts) / scale
        enc = encode_mesh_delta(delta_np)
        if enc is not None:
            deltas_out[sess.prim_path] = enc
        sess.sync_mask_from_gpu()
        m_enc = encode_mesh_mask(sess.mask)
        if m_enc is not None:
            masks_out[sess.prim_path] = m_enc
        sess.dirty = False
        sess.mask_dirty = False
    if not active_layer_id:
        layers = cfg.get("layers") if isinstance(cfg, dict) and isinstance(cfg.get("layers"), list) else []
        active_layer_id = str(layers[0].get("id") or "layer-1") if layers and isinstance(layers[0], dict) else "layer-1"
    return active_layer_id, deltas_out, masks_out


def project_session_dots(stage, cam_basis: dict | None, frame: float = 0.0) -> list[dict]:
    """Project any placed surface dots on active sessions for ``stage`` to viewport coords."""
    if stage is None or not isinstance(cam_basis, dict):
        return []
    stage_id = id(stage)
    frame_key = round(float(frame), 4)
    projected: list[dict] = []
    handled_paths: set[str] = set()

    for (sid, b_path, h_path, cached_frame, _lid), host in reversed(_WHOLE_HUMAN_SESSIONS.items()):
        if sid != stage_id:
            continue
        if cached_frame is not None and cached_frame != frame_key:
            continue
        mgr = getattr(host, "dot_manager", None)
        if mgr is not None and mgr.dots:
            if mgr._active_drag is None and hasattr(host, "_part_pairs") and hasattr(host, "_weld_map"):
                (_, b_s), (_, h_s) = host._part_pairs
                if b_s.dirty or h_s.dirty or not getattr(host, "_dots_pos_synced", False):
                    b_s.sync_pos_from_gpu(); h_s.sync_pos_from_gpu()
                    host.pos_world[:] = host._weld_map.merge(b_s.pos_world, h_s.pos_world).astype(np.float32)
                    host._dots_pos_synced = True
            projected.extend(
                mgr.project_dots(
                    host.pos_world,
                    host.tris,
                    cam_basis,
                    anatomy_atlas=getattr(host, "anatomy_atlas", None),
                )
            )
            handled_paths.add(b_path)
            handled_paths.add(h_path)

    for (sid, prim_path, cached_frame, _lid), sess in reversed(_CACHE_SESSIONS.items()):
        if sid != stage_id or prim_path in handled_paths:
            continue
        if cached_frame is not None and cached_frame != frame_key:
            continue
        mgr = getattr(sess, "dot_manager", None)
        if mgr is not None and mgr.dots:
            if mgr._active_drag is None and sess.dirty:
                sess.sync_pos_from_gpu()
            projected.extend(
                mgr.project_dots(
                    sess.pos_world,
                    sess.tris,
                    cam_basis,
                    anatomy_atlas=getattr(sess, "anatomy_atlas", None),
                )
            )
            handled_paths.add(prim_path)

    return projected


def get_cache_mask_vertex_colors(stage, cfg: dict | None, frame: float = 0.0):
    """Return `[(prim_path, colors_np)]` float32 `(N, 3)` RGB vertex colors for mask visualization.

    Unmasked (`0.0`) renders as neutral clay grey `(0.65, 0.67, 0.70)` and masked (`1.0`)
    renders as deep magenta-crimson `(0.80, 0.14, 0.42)` with smooth linear blending.
    """
    from pxr import Usd, UsdGeom

    if not isinstance(cfg, dict) or stage is None:
        return []
    target_query = str(cfg.get("targetQuery") or "")
    prims = _collect_target_meshes(stage, target_query, make_editable=False)
    if not prims:
        return []

    unmasked_rgb = np.array([0.65, 0.67, 0.70], dtype=np.float32)
    masked_rgb = np.array([0.80, 0.14, 0.42], dtype=np.float32)
    delta_rgb = masked_rgb - unmasked_rgb

    mask_map = cfg.get("maskWeights") if isinstance(cfg.get("maskWeights"), dict) else {}
    out = []
    stage_id = id(stage)
    frame_key = round(float(frame), 4)
    for prim in prims:
        prim_path = str(prim.GetPath())
        mesh = UsdGeom.Mesh(prim)
        pts_attr = mesh.GetPointsAttr()
        if not pts_attr:
            continue
        sess = _CACHE_SESSIONS.get((stage_id, prim_path, frame_key))
        if sess is not None:
            sess.sync_mask_from_gpu()
            w = np.clip(sess.mask, 0.0, 1.0).astype(np.float32)
        else:
            sample_times = pts_attr.GetTimeSamples()
            tc = Usd.TimeCode(float(frame)) if sample_times else Usd.TimeCode.Default()
            raw = pts_attr.Get(tc)
            if not raw:
                continue
            w = decode_mesh_mask(mask_map.get(prim_path), len(raw))
        colors = np.ascontiguousarray(unmasked_rgb[None, :] + w[:, None] * delta_rgb[None, :], dtype=np.float32)
        out.append((prim_path, colors))
    return out
