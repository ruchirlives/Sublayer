"""Under-the-hood coarse spatial-clustering cloth proxy for dense meshes.

When a sculpted garment has > `PROXY_VERTEX_THRESHOLD` vertices (e.g., 95k-vert
subdivided or solidified dress), direct per-vertex Jacobi XPBD converges slowly
because tension only travels 1 edge ring per iteration.

This module automatically builds a compact (~3k–5k node) proxy graph from the
fine mesh via surface-area-adaptive 3D voxel clustering, solves cloth XPBD on
the coarse proxy, and smoothly reconstructs all fine vertices using 4-neighbor
inverse-distance displacement interpolation (preserving fine wrinkles, seams,
and solidified shell thickness with zero visible double meshes).
"""

from __future__ import annotations

import numpy as np

PROXY_VERTEX_THRESHOLD = 8000
TARGET_PROXY_NODES = 4000


def _proxy_edges(triangles: np.ndarray) -> np.ndarray:
    starts = triangles.reshape(-1)
    ends = triangles[:, [1, 2, 0]].reshape(-1)
    lo = np.minimum(starts, ends).astype(np.int64)
    hi = np.maximum(starts, ends).astype(np.int64)
    return (lo << 32) | hi


def _refine_proxy_surface(pos: np.ndarray, tris: np.ndarray, roots: np.ndarray):
    """Keep source vertices where voxel collapse would leave an unsupported edge."""
    vertex_ids = np.arange(len(pos), dtype=np.int32)
    while True:
        _, mapping, counts = np.unique(roots, return_inverse=True, return_counts=True)
        proxy_pos = np.zeros((len(counts), 3), dtype=np.float32)
        np.add.at(proxy_pos, mapping, pos)
        proxy_pos /= counts[:, None].astype(np.float32)

        mapped = mapping[tris]
        corners = proxy_pos[mapped]
        areas = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        nonzero = areas[areas > 1.0e-12]
        min_area = max(1.0e-12, float(np.median(nonzero)) * 1.0e-6) if len(nonzero) else 1.0e-12
        valid = areas > min_area
        faces = mapped[valid]

        # A collapsed face may disappear only when its remaining edges still have
        # a triangle. Newton derives particle mass and elasticity from those faces.
        edges = _proxy_edges(mapped)
        surface_edges = np.unique(_proxy_edges(faces))
        has_edge = (edges >> 32) != (edges & 0xFFFFFFFF)
        missing_edge = has_edge & ~np.isin(edges, surface_edges)
        covered = np.zeros(len(counts), dtype=bool)
        covered[faces] = True
        needs_detail = missing_edge.reshape(-1, 3).any(axis=1) | ~covered[mapped].all(axis=1)
        if not np.any(needs_detail):
            return mapping, counts, proxy_pos, faces

        split = np.zeros(len(counts), dtype=bool)
        split[mapped[needs_detail]] = True
        restore = split[mapping] & (counts[mapping] > 1)
        if not np.any(restore):
            return mapping, counts, proxy_pos, faces
        roots[restore] = vertex_ids[restore]


def detect_garment_seam_pairs(
    verts_world: np.ndarray,
    tris: np.ndarray,
    seam_tol: float = 0.0025,
) -> list[tuple[int, int]]:
    """Detect coincident boundary vertices across disconnected garment panels (e.g. unwelded MD seams).

    Only considers boundary vertices (incident to a single-triangle boundary edge) belonging to
    different connected topology components so overlapping interior cloth folds are never glued.
    """
    if seam_tol <= 0.0:
        return []
    pos = np.ascontiguousarray(verts_world, dtype=np.float32)
    n_verts = int(pos.shape[0])
    t2d = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    if n_verts < 4 or t2d.shape[0] < 2:
        return []

    # 1. Connected components via path-compressed union-find
    parent = list(range(n_verts))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in t2d.tolist():
        ra = find(a)
        rb = find(b)
        if rb != ra:
            parent[rb] = ra
        rc = find(c)
        if rc != ra:
            parent[rc] = ra
    comp = np.fromiter((find(i) for i in range(n_verts)), dtype=np.int32, count=n_verts)
    if len(np.unique(comp)) <= 1:
        return []

    # 2. Boundary vertices (incident to edges appearing in only 1 triangle)
    e0 = np.concatenate([t2d[:, 0], t2d[:, 1], t2d[:, 2]])
    e1 = np.concatenate([t2d[:, 1], t2d[:, 2], t2d[:, 0]])
    lo = np.minimum(e0, e1).astype(np.int64)
    hi = np.maximum(e0, e1).astype(np.int64)
    ekeys = (lo << 32) | hi
    uniq_e, e_counts = np.unique(ekeys, return_counts=True)
    bnd_e = uniq_e[e_counts == 1]
    if bnd_e.size == 0:
        return []
    bnd_verts = np.unique(
        np.concatenate([(bnd_e >> 32).astype(np.int32), (bnd_e & 0xFFFFFFFF).astype(np.int32)])
    )
    if bnd_verts.size < 2:
        return []

    # 3. Spatial hash on boundary vertices to match nearest vertex in a different component within seam_tol
    tol = float(seam_tol)
    tol2 = tol * tol
    bpts = pos[bnd_verts]
    bcomp = comp[bnd_verts]
    bmin = bpts.min(axis=0)
    cell = np.floor((bpts - bmin[None, :]) / tol).astype(np.int64)
    grid: dict[tuple[int, int, int], list[int]] = {}
    for idx_local, (ix, iy, iz) in enumerate(cell.tolist()):
        k = (ix, iy, iz)
        lst = grid.get(k)
        if lst is None:
            grid[k] = [idx_local]
        else:
            lst.append(idx_local)

    seam_pairs: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for idx_local, (ix, iy, iz) in enumerate(cell.tolist()):
        c_u = int(bcomp[idx_local])
        p_u = bpts[idx_local]
        best_j = -1
        best_d2 = tol2
        for dx, dy, dz in offsets:
            nbrs = grid.get((ix + dx, iy + dy, iz + dz))
            if not nbrs:
                continue
            for j in nbrs:
                if int(bcomp[j]) == c_u:
                    continue
                d = bpts[j] - p_u
                d2 = float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                if d2 <= best_d2:
                    best_d2 = d2
                    best_j = j
        if best_j >= 0:
            u = int(bnd_verts[idx_local])
            v = int(bnd_verts[best_j])
            pair = (u, v) if u < v else (v, u)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                seam_pairs.append(pair)
    return seam_pairs


def build_cloth_proxy(
    verts_world: np.ndarray,
    tris: np.ndarray,
    target_nodes: int = TARGET_PROXY_NODES,
    seam_tol: float = 0.0,
):
    """Build a coarse cloth proxy graph and 4-neighbor fine-to-proxy binding.

    Returns a dict with:
    - `n_proxy`: int
    - `proxy_pos`: `(P, 3)` float32
    - `proxy_normals`: `(P, 3)` float32
    - `vert_to_cluster`: `(N,)` int32
    - `cluster_counts`: `(P,)` int32
    - `edge_v0`, `edge_v1`, `edge_rest`: structural proxy edges
    - `bend_v0`, `bend_v1`, `bend_rest`: interior proxy bending pairs
    - `bind_idx`: `(N * 4,)` int32 — 4 bound proxy node indices per fine vertex
    - `bind_w`: `(N * 4,)` float32 — normalized weights summing to 1.0
    """
    pos = np.ascontiguousarray(verts_world, dtype=np.float32)
    n_verts = int(pos.shape[0])
    t2d = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)

    # 1. Surface-area-adaptive voxel cell size
    v0 = pos[t2d[:, 0]]
    v1 = pos[t2d[:, 1]]
    v2 = pos[t2d[:, 2]]
    face_cross = np.cross(v1 - v0, v2 - v0)
    face_areas = 0.5 * np.linalg.norm(face_cross, axis=1)
    total_area = float(np.sum(face_areas))
    bbox_min = pos.min(axis=0)
    bbox_max = pos.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))

    if total_area > 1.0e-8:
        cell = float(np.sqrt(total_area / max(200, int(target_nodes))))
    else:
        cell = max(1.0e-4, bbox_diag / 64.0)
    cell = max(cell, bbox_diag * 1.0e-4, 1.0e-5)

    # 2. Cluster only vertices connected by mesh edges within the same voxel.
    # Nearby folds and layers must remain independent when they come into contact.
    ijk = np.floor((pos - bbox_min[None, :]) / cell).astype(np.int64)
    # Pack (ix, iy, iz) into a single int64 key (20 bits each -> up to 1M voxels/axis)
    keys = (ijk[:, 0] << 40) | ((ijk[:, 1] & 0xFFFFF) << 20) | (ijk[:, 2] & 0xFFFFF)
    edge_starts = t2d.reshape(-1)
    edge_ends = t2d[:, [1, 2, 0]].reshape(-1)
    same_voxel = keys[edge_starts] == keys[edge_ends]
    parents = list(range(n_verts))

    def find(vertex: int) -> int:
        while parents[vertex] != vertex:
            parents[vertex] = parents[parents[vertex]]
            vertex = parents[vertex]
        return vertex

    for start, end in zip(edge_starts[same_voxel].tolist(), edge_ends[same_voxel].tolist()):
        parents[find(end)] = find(start)
    seam_pairs = detect_garment_seam_pairs(pos, t2d, seam_tol=seam_tol) if seam_tol > 0.0 else []
    for u, v in seam_pairs:
        if keys[u] == keys[v]:
            parents[find(v)] = find(u)
    roots = np.fromiter((find(vertex) for vertex in range(n_verts)), dtype=np.int32, count=n_verts)
    # Degenerate source faces cannot support an elastic constraint at any resolution.
    min_area = max(1.0e-12, float(np.median(face_areas)) * 1.0e-6) if len(face_areas) else 1.0e-12
    vert_to_cluster, cluster_counts, proxy_pos, ptris = _refine_proxy_surface(
        pos, t2d[face_areas > min_area], roots
    )
    vert_to_cluster = vert_to_cluster.astype(np.int32)
    cluster_counts = cluster_counts.astype(np.int32)
    n_proxy = int(cluster_counts.size)

    # 3. Average the original surface normals over each proxy cluster.
    fine_normals = np.zeros_like(pos, dtype=np.float32)
    np.add.at(fine_normals, t2d[:, 0], face_cross)
    np.add.at(fine_normals, t2d[:, 1], face_cross)
    np.add.at(fine_normals, t2d[:, 2], face_cross)
    proxy_normals = np.zeros((n_proxy, 3), dtype=np.float32)
    np.add.at(proxy_normals, vert_to_cluster, fine_normals)
    pn_len = np.linalg.norm(proxy_normals, axis=1, keepdims=True)
    valid_n = pn_len[:, 0] > 1.0e-8
    proxy_normals[valid_n] /= pn_len[valid_n]
    proxy_normals[~valid_n] = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # 4. Keep structural edges and reconstruction adjacency on the solved surface.
    proxy_edge_keys = _proxy_edges(ptris)
    if seam_pairs:
        seam_arr = np.asarray(seam_pairs, dtype=np.int32)
        sc0 = vert_to_cluster[seam_arr[:, 0]]
        sc1 = vert_to_cluster[seam_arr[:, 1]]
        diff_c = sc0 != sc1
        if np.any(diff_c):
            lo_s = np.minimum(sc0[diff_c], sc1[diff_c]).astype(np.int64)
            hi_s = np.maximum(sc0[diff_c], sc1[diff_c]).astype(np.int64)
            seam_keys = (lo_s << 32) | hi_s
            proxy_edge_keys = np.concatenate([proxy_edge_keys, seam_keys])
    uniq_edges = np.unique(proxy_edge_keys)
    edge_v0 = (uniq_edges >> 32).astype(np.int32)
    edge_v1 = (uniq_edges & 0xFFFFFFFF).astype(np.int32)
    if edge_v0.size > 0:
        edge_rest = np.linalg.norm(proxy_pos[edge_v1] - proxy_pos[edge_v0], axis=1).astype(np.float32)
        edge_rest = np.maximum(edge_rest, 1.0e-5)
    else:
        edge_rest = np.zeros((0,), dtype=np.float32)

    # 5. Proxy bending pairs from non-degenerate proxy triangles
    bend_v0_list = []
    bend_v1_list = []
    if ptris.shape[0] > 0:
        # Deduplicate proxy triangles by sorted vertex triple
        ptris_sorted = np.sort(ptris, axis=1)
        tri_keys = (
            (ptris_sorted[:, 0].astype(np.int64) << 40)
            | (ptris_sorted[:, 1].astype(np.int64) << 20)
            | ptris_sorted[:, 2].astype(np.int64)
        )
        _, uniq_ti = np.unique(tri_keys, return_index=True)
        ptris = ptris[uniq_ti]
        edge_to_opp: dict[tuple[int, int], int] = {}
        for c0, c1, c2 in ptris.tolist():
            for a, b, opp in ((c0, c1, c2), (c1, c2, c0), (c2, c0, c1)):
                k = (a, b) if a < b else (b, a)
                prev = edge_to_opp.get(k)
                if prev is None:
                    edge_to_opp[k] = opp
                elif prev >= 0 and prev != opp:
                    bend_v0_list.append(prev)
                    bend_v1_list.append(opp)
                    edge_to_opp[k] = -1  # already paired
    proxy_tris = np.ascontiguousarray(ptris.reshape(-1), dtype=np.int32) if ptris.shape[0] > 0 else np.zeros((0,), dtype=np.int32)
    bend_v0 = np.asarray(bend_v0_list, dtype=np.int32)
    bend_v1 = np.asarray(bend_v1_list, dtype=np.int32)
    if bend_v0.size > 0:
        bend_rest = np.linalg.norm(proxy_pos[bend_v1] - proxy_pos[bend_v0], axis=1).astype(np.float32)
        bend_rest = np.maximum(bend_rest, 1.0e-5)
    else:
        bend_rest = np.zeros((0,), dtype=np.float32)

    # 6. Proxy 1-ring CSR adjacency + up to 8 candidate neighbor clusters per proxy node
    max_cand = 8
    cand_table = np.repeat(np.arange(n_proxy, dtype=np.int32)[:, None], max_cand, axis=1)
    cand_fill = np.ones((n_proxy,), dtype=np.int32)
    adj_lists: list[list[int]] = [[] for _ in range(n_proxy)]
    for a, b in zip(edge_v0.tolist(), edge_v1.tolist()):
        adj_lists[a].append(b)
        adj_lists[b].append(a)
        fa = int(cand_fill[a])
        if fa < max_cand:
            cand_table[a, fa] = b
            cand_fill[a] = fa + 1
        fb = int(cand_fill[b])
        if fb < max_cand:
            cand_table[b, fb] = a
            cand_fill[b] = fb + 1
    adj_offsets = np.zeros((n_proxy + 1,), dtype=np.int32)
    adj_neighbors_list: list[int] = []
    for i, nbrs in enumerate(adj_lists):
        adj_neighbors_list.extend(nbrs)
        adj_offsets[i + 1] = len(adj_neighbors_list)
    adj_neighbors = np.asarray(adj_neighbors_list, dtype=np.int32)

    # 7. Vectorized 4-nearest smooth IDW binding per fine vertex
    # Gather the 8 candidate proxy clusters for every fine vertex: shape (N, 8)
    v_cands = cand_table[vert_to_cluster]  # (N, 8)
    cand_pts = proxy_pos[v_cands]  # (N, 8, 3)
    d2 = np.sum((cand_pts - pos[:, None, :]) ** 2, axis=2)  # (N, 8)

    # Mask duplicate padded entries beyond cand_fill[c]
    col_idx = np.arange(max_cand, dtype=np.int32)[None, :]
    valid_col = col_idx < cand_fill[vert_to_cluster][:, None]
    d2 = np.where(valid_col, d2, np.float32(1.0e30))

    # Pick 4 nearest candidates per fine vertex
    top4 = np.argpartition(d2, kth=3, axis=1)[:, :4]
    rows = np.arange(n_verts, dtype=np.int32)[:, None]
    bind_idx_2d = v_cands[rows, top4].astype(np.int32)
    bind_d2 = d2[rows, top4]
    valid_4 = bind_d2 < np.float32(1.0e29)

    eps2 = np.float32((cell * 0.5) ** 2 + 1.0e-10)
    raw_w = np.where(valid_4, np.float32(1.0) / (bind_d2 + eps2), np.float32(0.0))
    w_sum = np.sum(raw_w, axis=1, keepdims=True)
    # Safety: if somehow all 0, fall back to weight 1.0 on own cluster
    bad = w_sum[:, 0] <= 1.0e-12
    if np.any(bad):
        raw_w[bad, 0] = 1.0
        bind_idx_2d[bad, 0] = vert_to_cluster[bad]
        w_sum = np.sum(raw_w, axis=1, keepdims=True)
    bind_w_2d = (raw_w / w_sum).astype(np.float32)

    return {
        "n_proxy": n_proxy,
        "proxy_pos": np.ascontiguousarray(proxy_pos, dtype=np.float32),
        "proxy_normals": np.ascontiguousarray(proxy_normals, dtype=np.float32),
        "vert_to_cluster": vert_to_cluster,
        "cluster_counts": cluster_counts,
        "tris": proxy_tris,
        "edge_v0": edge_v0,
        "edge_v1": edge_v1,
        "edge_rest": edge_rest,
        "bend_v0": bend_v0,
        "bend_v1": bend_v1,
        "bend_rest": bend_rest,
        "adj_offsets": adj_offsets,
        "adj_neighbors": adj_neighbors,
        "bind_idx": np.ascontiguousarray(bind_idx_2d.reshape(-1), dtype=np.int32),
        "bind_w": np.ascontiguousarray(bind_w_2d.reshape(-1), dtype=np.float32),
    }


def aggregate_proxy_mask(fine_mask: np.ndarray, vert_to_cluster: np.ndarray, n_proxy: int) -> np.ndarray:
    """Aggregate fine-vertex mask weights `[0, 1]` onto proxy nodes (max pin per cluster)."""
    pm = np.zeros((n_proxy,), dtype=np.float32)
    if fine_mask.size > 0 and n_proxy > 0:
        np.maximum.at(pm, vert_to_cluster, np.clip(fine_mask, 0.0, 1.0))
    return pm


def recompute_proxy_positions(
    fine_pos: np.ndarray,
    vert_to_cluster: np.ndarray,
    cluster_counts: np.ndarray,
    n_proxy: int,
) -> np.ndarray:
    """Recompute proxy node centroids from current fine vertex positions (e.g. after sculpt strokes)."""
    pp = np.zeros((n_proxy, 3), dtype=np.float32)
    np.add.at(pp, vert_to_cluster, fine_pos)
    pp /= np.maximum(1, cluster_counts)[:, None].astype(np.float32)
    return pp


def compute_proxy_rotations_cpu(
    proxy_start: np.ndarray,
    proxy_cur: np.ndarray,
    adj_offsets: np.ndarray,
    adj_neighbors: np.ndarray,
) -> np.ndarray:
    """Compute per-proxy 3x3 best-fit rotations R[i] from 1-ring proxy neighbors via polar SVD."""
    p0 = np.asarray(proxy_start, dtype=np.float32)
    p1 = np.asarray(proxy_cur, dtype=np.float32)
    n_proxy = int(p0.shape[0])
    cov = np.broadcast_to(np.eye(3, dtype=np.float32) * 1.0e-6, (n_proxy, 3, 3)).copy()
    deg = np.diff(adj_offsets)
    if adj_neighbors.size > 0:
        src = np.repeat(np.arange(n_proxy, dtype=np.int32), deg)
        dst = adj_neighbors
        d0 = p0[dst] - p0[src]
        d1 = p1[dst] - p1[src]
        outer = d1[:, :, None] * d0[:, None, :]
        np.add.at(cov, src, outer)
    u, _s, vt = np.linalg.svd(cov)
    r = u @ vt
    det = np.linalg.det(r)
    neg = det < 0.0
    if np.any(neg):
        u[neg, :, 2] *= -1.0
        r[neg] = u[neg] @ vt[neg]
    return r.astype(np.float32)


def reconstruct_fine_from_proxy_cpu(
    fine_start: np.ndarray,
    fine_mask: np.ndarray,
    proxy_start: np.ndarray,
    proxy_cur: np.ndarray,
    proxy: dict,
) -> np.ndarray:
    """Rotation-aware 4-neighbor fine mesh reconstruction from deformed proxy nodes."""
    n_verts = int(fine_start.shape[0])
    b_idx = proxy["bind_idx"].reshape(n_verts, 4)
    b_w = proxy["bind_w"].reshape(n_verts, 4)
    rots = compute_proxy_rotations_cpu(
        proxy_start, proxy_cur, proxy["adj_offsets"], proxy["adj_neighbors"]
    )
    local_off = fine_start[:, None, :] - proxy_start[b_idx]  # (N, 4, 3)
    rotated = np.einsum("nkij,nkj->nki", rots[b_idx], local_off)
    cand = proxy_cur[b_idx] + rotated
    blended = np.sum(cand * b_w[:, :, None], axis=1)
    m = np.clip(1.0 - fine_mask, 0.0, 1.0)[:, None].astype(np.float32)
    return (fine_start + (blended - fine_start) * m).astype(np.float32)
