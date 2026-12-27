"""Conforming skin-to-ecorche prism-tetrahedral FEM shell builder.

Replaces axis-aligned Cartesian voxel cages with a surface-conforming 2-layer
triangular-prism-to-3-tetrahedra volumetric shell built from `cloth_proxy`:
  - Outer layer (0 .. n_proxy-1): sits directly on the skin surface so Newton's
    surface membrane triangles align smoothly with body curvature (zero cubic
    staircase lumps at any limb angle).
  - Inner layer (n_proxy .. 2*n_proxy-1): deep-fascia boundary extruded inward
    to the ray-cast muscle/bone clearance (kinematic mass=0 nodes that track
    live 3D Z-Anatomy muscle hypertrophy and wasting directly).
  - Fine-mesh binding: 4-neighbor smooth IDW displacement weights so rest-pose
    detail (lips, eyelids, fingernails, pores) is preserved with zero error.
"""
from __future__ import annotations

import numpy as np

from cloth_proxy import build_cloth_proxy
from ecorche_tissue import _prism_to_tets


def split_fat_pad_prisms(cage, skin_points, pad_weights, prism_faces):
    """Duplicate complete fascia columns at pad interfaces, preserving prism topology.

    Each pad gets its own closed tetrahedral component. The skin remains a
    single fine surface bound to the appropriate side of each interface.
    """
    n = cage["n_proxy"]
    weights = np.asarray(pad_weights, dtype=np.float32)
    if weights.ndim != 2 or len(weights) != len(skin_points) or not weights.shape[1]:
        return cage
    clusters = cage["vert_to_cluster"]
    count = np.maximum(np.bincount(clusters, minlength=n), 1)
    distribution = np.column_stack([np.bincount(clusters, weights=weights[:, j], minlength=n) / count
                                    for j in range(weights.shape[1])])
    face_weights = distribution[prism_faces].mean(axis=1)
    # Keep a separate background component for regions without a named pad.
    face_pad = np.where(face_weights.max(axis=1) > .025, face_weights.argmax(axis=1), -1).astype(np.int32)
    slots = weights.shape[1] + 1
    keys = prism_faces.ravel().astype(np.int64) * slots + np.repeat(face_pad + 1, 3)
    # Retain original unused columns for skin binding; they stay pinned.
    present = np.zeros(n, dtype=bool)
    present[prism_faces.ravel()] = True
    keys = np.unique(np.concatenate((keys, np.flatnonzero(~present).astype(np.int64) * slots)))
    source = (keys // slots).astype(np.int32)
    pads = (keys % slots - 1).astype(np.int32)
    nn = len(source)
    lookup = np.full((n, slots), -1, dtype=np.int32)
    lookup[source, pads + 1] = np.arange(nn, dtype=np.int32)
    primary = np.full(n, -1, dtype=np.int32)
    primary[source] = np.arange(nn, dtype=np.int32)
    desired_pad = np.where(weights.max(axis=1) > .02, weights.argmax(axis=1), -1)
    cluster_new = lookup[clusters, desired_pad + 1]
    cluster_new = np.where(cluster_new >= 0, cluster_new, primary[clusters]).astype(np.int32)
    old_bind = cage["skin_tet_v"]
    mapped_bind = lookup[old_bind, desired_pad[:, None] + 1]
    mapped_bind = np.where(mapped_bind >= 0, mapped_bind, primary[old_bind]).astype(np.int32)
    triangle_new = lookup[prism_faces, face_pad[:, None] + 1]
    old_tets = cage["cage_tets"]
    tet_pad = np.tile(face_pad, 3)
    mapped = lookup[old_tets % n, tet_pad[:, None] + 1] + (old_tets >= n) * nn
    mapped = mapped.astype(np.int32)
    # The two copies of each septum must meet without starting interpenetrating.
    # Open a sub-millimetre contact gap along the tangent toward each pad.
    old_vertices = cage["cage_verts"]
    vertices = np.vstack((old_vertices[source], old_vertices[source + n])).astype(np.float32)
    duplicate = np.bincount(source, minlength=n)[source] > 1
    centers = vertices[triangle_new].mean(axis=1)
    inset = np.zeros((nn, 3), dtype=np.float32)
    for j in range(3):
        np.add.at(inset, triangle_new[:, j], centers - vertices[triangle_new[:, j]])
    normals = cage["proxy_normals"][source]
    inset -= normals * np.einsum("ij,ij->i", inset, normals)[:, None]
    length = np.linalg.norm(inset, axis=1)
    inset *= (np.minimum(.0003, length) / np.maximum(length, 1e-8) * duplicate)[:, None]
    shifted = vertices.copy()
    shifted[:nn] += inset
    shifted[nn:] += inset
    def determinant(points):
        t = points[mapped].astype(np.float64)
        return np.einsum("ij,ij->i", t[:, 1]-t[:, 0], np.cross(t[:, 2]-t[:, 0], t[:, 3]-t[:, 0]))
    old_det = determinant(vertices)
    for _ in range(4):
        bad = determinant(shifted) < .35 * old_det
        if not np.any(bad):
            break
        affected = np.unique(mapped[bad] % nn)
        shifted[affected] = vertices[affected]
        shifted[affected + nn] = vertices[affected + nn]
    if np.any(determinant(shifted) <= 0.0):
        shifted = vertices
    remap = np.concatenate((source, source + n))
    result = dict(cage)
    for name in ("proxy_depth", "fat_seed_depth", "fat_base_depth", "signed_fascia_depth", "proxy_normals"):
        result[name] = cage[name][source].copy()
    for name in ("pinned", "cage_ligament_w", "norm_depth", "nearest_skin", "bone_n"):
        result[name] = cage[name][remap].copy()
    # Representatives selected on the same pad support local growth and skin binding.
    distance = np.linalg.norm(np.asarray(skin_points) - shifted[cluster_new], axis=1)
    order = np.argsort(distance)[::-1]
    representative = result["nearest_skin"][:nn].copy()
    representative[cluster_new[order]] = order.astype(np.int32)
    result["nearest_skin"] = np.concatenate((representative, representative))
    result["live_ligament_w"] = cage["cage_ligament_w"][:n][source].copy()
    result["cage_ligament_w"][:nn] = np.maximum(result["cage_ligament_w"][:nn], duplicate.astype(np.float32) * .68)
    result.update(n_proxy=nn, proxy_tris=triangle_new, cage_verts=shifted, cage_tets=mapped,
                  skin_membrane_rest=cage.get("skin_membrane_rest", old_vertices[:n])[source].copy(),
                  skin_membrane_source=source,
                  vert_to_cluster=cluster_new, skin_tet_v=mapped_bind,
                  bone_p=np.vstack((shifted[nn:], shifted[nn:])),
                  cage_pad_id=np.concatenate((pads, pads)), pad_components=int(len(np.unique(face_pad))))
    return result


def build_conforming_prism_tet_cage(
    skin_rest: np.ndarray,
    skin_normals: np.ndarray,
    skin_tris: np.ndarray,
    skin_depth: np.ndarray,
    *,
    skin_protection: np.ndarray | None = None,
    skin_fat_weight: np.ndarray | None = None,
    skin_pad_weights: np.ndarray | None = None,
    skin_muscle_weight: np.ndarray | None = None,
    skin_boundary_pin: np.ndarray | None = None,
    skin_ligament: np.ndarray | None = None,
    skin_cartilage: np.ndarray | None = None,
    target_nodes: int | None = None,
) -> dict | None:
    """Build a conforming 2-layer prism-to-3-tet FEM shell from the fine skin mesh."""
    pts = np.ascontiguousarray(skin_rest, dtype=np.float32)
    nrms = np.ascontiguousarray(skin_normals, dtype=np.float32)
    t_arr = np.ascontiguousarray(skin_tris, dtype=np.int32).reshape(-1, 3)
    n_skin = len(pts)
    if n_skin < 8 or len(t_arr) < 4:
        return None

    bbox_min = pts.min(axis=0)
    bbox_max = pts.max(axis=0)
    max_ext = float(np.max(bbox_max - bbox_min))
    is_body = max_ext > 0.6
    if target_nodes is None:
        target_nodes = 4400 if (is_body and n_skin > 40000) else (3600 if is_body else 2400)

    proxy = build_cloth_proxy(pts, t_arr, target_nodes=min(target_nodes, max(64, n_skin)))
    n_p = int(proxy["n_proxy"])
    ptris = proxy["tris"].reshape(-1, 3).copy()
    if n_p < 4 or len(ptris) < 2:
        return None

    outer_pos = proxy["proxy_pos"].astype(np.float64)
    outer_nrm = proxy["proxy_normals"].astype(np.float64)
    v2c = proxy["vert_to_cluster"]
    c_counts = np.maximum(proxy["cluster_counts"].astype(np.float64), 1.0)

    # Smooth extrusion normals across 3 proxy-graph passes so concave folds
    # (armpits, groin, eyelids, finger webs) extrude coherently without crossing.
    ev0 = proxy["edge_v0"]
    ev1 = proxy["edge_v1"]
    p_ea = np.concatenate([ev0, ev1])
    p_eb = np.concatenate([ev1, ev0])
    p_deg = np.maximum(np.bincount(p_ea, minlength=n_p).astype(np.float64), 1.0)
    for _ in range(3):
        outer_nrm = np.column_stack([
            0.50 * outer_nrm[:, c] + 0.50 * (np.bincount(p_ea, weights=outer_nrm[p_eb, c], minlength=n_p) / p_deg)
            for c in range(3)
        ])
    n_len = np.maximum(np.linalg.norm(outer_nrm, axis=1, keepdims=True), 1e-8)
    outer_nrm /= n_len

    # Orient all proxy triangles consistently outward relative to outer_nrm
    fn = np.cross(
        outer_pos[ptris[:, 1]] - outer_pos[ptris[:, 0]],
        outer_pos[ptris[:, 2]] - outer_pos[ptris[:, 0]],
    )
    avg_tn = outer_nrm[ptris[:, 0]] + outer_nrm[ptris[:, 1]] + outer_nrm[ptris[:, 2]]
    flip_t = np.einsum("ij,ij->i", fn, avg_tn) < 0.0
    if np.any(flip_t):
        ptris[flip_t, 1], ptris[flip_t, 2] = ptris[flip_t, 2].copy(), ptris[flip_t, 1].copy()

    # Separate anatomical thickness from the small numerical thickness
    # required by a nonsingular tetrahedron. A lean region still has fascia
    # and can acquire new fat; an embedded skin vertex has outward fascia.
    max_thick = .055 if is_body else .026
    seed = .003 if is_body else .002
    measured = np.asarray(skin_depth, dtype=np.float64)
    valid_fine = np.isfinite(measured)
    valid_cluster = (np.bincount(v2c, weights=valid_fine.astype(np.float64), minlength=n_p) / c_counts) >= .75
    signed_depth = np.clip(np.where(valid_fine, measured, 0.0), -max_thick, max_thick)
    signed_proxy = np.bincount(v2c, weights=signed_depth, minlength=n_p) / c_counts
    outward_fascia = np.bincount(v2c, weights=np.maximum(-signed_depth, 0.0), minlength=n_p) / c_counts
    signed_proxy = np.where(outward_fascia > 0.0, -outward_fascia, signed_proxy)
    # Smooth the positive depth field conservatively; never invent a negative gap.
    fine_d = np.maximum(signed_depth, 0.0)
    base_depth = np.bincount(v2c, weights=fine_d, minlength=n_p) / c_counts
    depth_limit = base_depth.copy()
    if len(ev0):
        e_len = np.linalg.norm(outer_pos[ev1] - outer_pos[ev0], axis=1)
        mean_elen = np.bincount(p_ea, weights=np.concatenate([e_len, e_len]), minlength=n_p) / p_deg
        depth_limit = np.minimum(depth_limit, np.maximum(mean_elen * 2.1, seed))
    for _ in range(2):
        base_depth = .55 * base_depth + .45 * (np.bincount(p_ea, weights=base_depth[p_eb], minlength=n_p) / p_deg)
    base_depth = np.clip(np.minimum(base_depth, depth_limit), 0.0, max_thick)
    base_depth = np.where(outward_fascia > .0005, 0.0, base_depth)
    fascia_pos = outer_pos + outer_nrm * np.maximum(-signed_proxy, 0.0)[:, None] - outer_nrm * base_depth[:, None]
    p_depth = base_depth + seed
    outer_pos = fascia_pos + outer_nrm * p_depth[:, None]

    # Iteratively relax prism depth wherever high concavity would invert any of the 3 prism tets
    raw_tets = _prism_to_tets(ptris, n_p)
    # Establish each tetrahedron's orientation from a shallow extrusion. A
    # prism's three subdivisions need not share the same index parity.
    shallow = np.vstack((fascia_pos + outer_nrm * .0002, fascia_pos))
    reference = shallow[raw_tets]
    reference_det = np.einsum("ij,ij->i", reference[:, 1] - reference[:, 0],
                              np.cross(reference[:, 2] - reference[:, 0], reference[:, 3] - reference[:, 0]))
    reverse = reference_det < 0.0
    raw_tets[reverse, 1], raw_tets[reverse, 2] = raw_tets[reverse, 2].copy(), raw_tets[reverse, 1].copy()
    for _ in range(8):
        inner_pos = fascia_pos
        outer_pos = fascia_pos + outer_nrm * p_depth[:, None]
        cage_verts = np.vstack((outer_pos, inner_pos))
        corners = cage_verts[raw_tets]
        det = np.einsum("ij,ij->i", corners[:, 1] - corners[:, 0],
                        np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]))
        bad_t = det <= 1e-13
        if not np.any(bad_t):
            break
        bad_v = np.unique(raw_tets[bad_t].ravel() % n_p)
        p_depth[bad_v] = np.maximum(p_depth[bad_v] * .65, .0005)

    inner_pos = fascia_pos
    outer_pos = fascia_pos + outer_nrm * p_depth[:, None]
    cage_verts = np.vstack((outer_pos, inner_pos))
    seed_depth = np.minimum(seed, p_depth)
    base_depth = np.maximum(p_depth - seed_depth, 0.0)
    p0 = cage_verts[raw_tets[:, 0]]
    det = np.einsum(
        "ij,ij->i",
        cage_verts[raw_tets[:, 1]] - p0,
        np.cross(cage_verts[raw_tets[:, 2]] - p0, cage_verts[raw_tets[:, 3]] - p0),
    )
    # Keep complete prisms only; isolated sliver tetrahedra destabilize FEM.
    corners = cage_verts[raw_tets]
    edge_max = np.maximum.reduce([np.linalg.norm(corners[:, a] - corners[:, b], axis=1)
                                 for a, b in ((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))])
    valid_t = np.isfinite(det) & (det > np.maximum(1e-12, edge_max ** 3 * .002))
    valid_prism = valid_t.reshape(3, -1).all(axis=0) & valid_cluster[ptris].all(axis=1)
    cage_tets = raw_tets[np.tile(valid_prism, 3)].astype(np.int32)
    if len(cage_tets) == 0:
        return None

    # Representative fine skin vertex per proxy cluster (closest fine vertex in cluster)
    # Vectorized: pick fine vertex closest to outer_pos[v2c]
    d2_rep = np.sum((pts.astype(np.float64) - outer_pos[v2c]) ** 2, axis=1)
    order_rep = np.argsort(d2_rep)
    rep_skin = np.zeros(n_p, dtype=np.int32)
    # Assign in descending distance order so minimum distance overwrites last
    rep_skin[v2c[order_rep[::-1]]] = order_rep[::-1].astype(np.int32)
    nearest_skin = np.concatenate([rep_skin, rep_skin]).astype(np.int32)

    # Pinning: inner fascia layer (n_p .. 2*n_p-1) is always kinematic (mass=0) and
    # directly tracks live 3D Z-Anatomy muscles & bones; outer layer (0 .. n_p-1) is free
    # except at open seam boundaries and protected facial landmarks.
    outer_pin = np.zeros(n_p, dtype=bool)
    if skin_boundary_pin is not None:
        bp = np.asarray(skin_boundary_pin, dtype=bool)
        if np.any(bp):
            outer_pin |= np.bincount(v2c, weights=bp.astype(np.float64), minlength=n_p) > 0.0
    if skin_protection is not None:
        prot_p = np.bincount(v2c, weights=np.asarray(skin_protection, dtype=np.float64), minlength=n_p) / c_counts
        outer_pin |= prot_p > 0.40
    if skin_cartilage is not None:
        cart_p = np.bincount(v2c, weights=np.asarray(skin_cartilage, dtype=np.float64), minlength=n_p) / c_counts
        outer_pin |= cart_p > 0.28
    used = np.zeros(2 * n_p, dtype=bool)
    used[cage_tets.ravel()] = True
    outer_pin |= ~used[:n_p]
    pinned = np.concatenate([outer_pin, np.ones(n_p, dtype=bool)])

    # Aggregate fat, muscle, and retaining-ligament weights onto the 2-layer prism nodes
    if skin_fat_weight is not None:
        fw_p = (np.bincount(v2c, weights=np.asarray(skin_fat_weight, dtype=np.float64), minlength=n_p) / c_counts).astype(np.float32)
    else:
        fw_p = np.ones(n_p, dtype=np.float32)
    cage_fat_w = np.concatenate([fw_p, fw_p])
    tet_fat_w = cage_fat_w[cage_tets].mean(axis=1).astype(np.float32)

    if skin_ligament is not None:
        lig_p = (np.bincount(v2c, weights=np.asarray(skin_ligament, dtype=np.float64), minlength=n_p) / c_counts).astype(np.float32)
    else:
        lig_p = np.zeros(n_p, dtype=np.float32)
    if skin_protection is not None:
        prot_p32 = (np.bincount(v2c, weights=np.asarray(skin_protection, dtype=np.float64), minlength=n_p) / c_counts).astype(np.float32)
        lig_p = np.maximum(lig_p, np.clip(prot_p32 * 1.1, 0.0, 0.95))
    if not is_body:
        lig_p = np.maximum(lig_p, np.clip((0.28 - fw_p) / 0.28, 0.0, 1.0) * 0.88)
    else:
        if skin_muscle_weight is not None:
            mw_p = (np.bincount(v2c, weights=np.asarray(skin_muscle_weight, dtype=np.float64), minlength=n_p) / c_counts).astype(np.float32)
        else:
            mw_p = np.zeros(n_p, dtype=np.float32)
        lig_p = np.maximum(lig_p, np.clip((0.18 - np.maximum(fw_p, mw_p)) / 0.18, 0.0, 1.0) * 0.82)
    for _ in range(2):
        lig_p = (0.55 * lig_p + 0.45 * (np.bincount(p_ea, weights=lig_p[p_eb], minlength=n_p) / p_deg)).astype(np.float32)
    lig_p = np.clip(lig_p, 0.0, 0.95)
    cage_ligament_w = np.concatenate([lig_p, np.full(n_p, 0.95, dtype=np.float32)])

    # Normalized depth: 1.0 on outer epidermis layer, 0.0 on inner deep-fascia layer
    norm_depth = np.concatenate([np.ones(n_p, dtype=np.float32), np.zeros(n_p, dtype=np.float32)])
    # Tets with 3 outer + 1 inner vertex have superficial=0.75; 2+2 have 0.50; 1+3 have 0.25
    tet_superficial = norm_depth[cage_tets].mean(axis=1).astype(np.float32)

    bone_p = np.vstack((inner_pos, inner_pos)).astype(np.float32)
    bone_n = np.vstack((outer_nrm, outer_nrm)).astype(np.float32)
    cell_h = float(np.median(proxy["edge_rest"])) if len(proxy["edge_rest"]) else float(max_ext / 60.0)

    cage = {
        "is_conforming": True,
        "n_proxy": n_p,
        "proxy_tris": ptris.astype(np.int32),
        "skin_membrane_rest": proxy["proxy_pos"].astype(np.float32).copy(),
        "skin_membrane_source": np.arange(n_p, dtype=np.int32),
        "proxy_depth": p_depth.astype(np.float32),
        "fat_seed_depth": seed_depth.astype(np.float32),
        "fat_base_depth": base_depth.astype(np.float32),
        "signed_fascia_depth": signed_proxy.astype(np.float32),
        "proxy_normals": outer_nrm.astype(np.float32),
        "vert_to_cluster": v2c.astype(np.int32),
        "cage_verts": cage_verts.astype(np.float32),
        "cage_tets": cage_tets,
        "pinned": pinned,
        "cage_ligament_w": cage_ligament_w,
        "bone_p": bone_p,
        "bone_n": bone_n,
        "tet_fat_w": tet_fat_w,
        "tet_superficial": tet_superficial,
        "norm_depth": norm_depth,
        "nearest_skin": nearest_skin,
        "skin_tet_v": proxy["bind_idx"].reshape(n_skin, 4).astype(np.int32),
        "skin_bary": proxy["bind_w"].reshape(n_skin, 4).astype(np.float32),
        "cell_size": max(cell_h, 0.004),
    }
    if skin_pad_weights is not None and not is_body:
        return split_fat_pad_prisms(cage, pts, skin_pad_weights, ptris[valid_prism])
    return cage


class LiveFatPadSolver:
    """GPU position-based dynamics for the live, fascia-anchored fat cage.

    The original tetrahedra supply volume constraints. Separate pad boundary
    triangle BVHs supply collision contacts. Sculpting still uses Newton VBD;
    live playback avoids a full implicit solve and host round trips per step.
    """

    def __init__(self, session):
        wp = session._wp
        self.wp, self.device = wp, session._dev
        self.n = session.cage["n_proxy"]
        count = len(session.cage_verts)
        self.q = wp.empty(count, dtype=wp.vec3, device=self.device)
        wp.copy(self.q, session.state_0.particle_q)
        self.previous = wp.empty_like(self.q)
        self.velocity = wp.empty_like(self.q)
        self.acc = wp.zeros_like(self.q)
        self.weight = wp.zeros(count, dtype=float, device=self.device)
        self.bad = wp.zeros(count, dtype=int, device=self.device)
        triangles = session.cage["proxy_tris"]
        edges = np.unique(np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1), axis=0)
        self.edges = wp.array(edges, dtype=wp.vec2i, device=self.device)
        # The continuous epidermis spans the duplicated fat-pad interfaces.
        # Connect neighbouring original skin vertices across those interfaces,
        # without welding the independently simulated fat columns together.
        source = session.cage.get("skin_membrane_source", np.arange(self.n, dtype=np.int32))
        skin_rest = session.cage.get("skin_membrane_rest", session.cage_verts[:self.n])
        groups = {}
        for index, original in enumerate(source):
            groups.setdefault(int(original), []).append(index)
        original_edges = np.unique(np.sort(source[edges], axis=1), axis=0)
        membrane_edges = np.asarray([
            (a, b) for left, right in original_edges if left != right
            for a in groups[int(left)] for b in groups[int(right)]
        ], dtype=np.int32).reshape(-1, 2)
        lengths = np.linalg.norm(skin_rest[membrane_edges[:, 1]] - skin_rest[membrane_edges[:, 0]], axis=1)
        usable = lengths > 1e-5
        self.membrane_edges = wp.array(membrane_edges[usable], dtype=wp.vec2i, device=self.device)
        self.membrane_lengths = wp.array(lengths[usable].astype(np.float32), dtype=float, device=self.device)
        # Pair duplicated interface vertices that share the same original skin
        # vertex across split fat-pad boundaries so tangential sag stays smooth
        # across flank/belly/armpit seams instead of stepping or creasing.
        seam_list = [
            (grp[i], grp[j])
            for grp in groups.values()
            if len(grp) > 1
            for i in range(len(grp))
            for j in range(i + 1, len(grp))
        ]
        seam_arr = np.asarray(seam_list, dtype=np.int32).reshape(-1, 2)
        self.seam_pairs = wp.array(seam_arr, dtype=wp.vec2i, device=self.device)

        self.tets = wp.array(session.cage_tets, dtype=wp.vec4i, device=self.device)
        self.normals = wp.array(session.cage["proxy_normals"], dtype=wp.vec3, device=self.device)
        self.seed = wp.array(session.cage["fat_seed_depth"], dtype=float, device=self.device)
        self.target = None
        self.reference = wp.empty_like(self.q)
        self.depth = wp.empty(self.n, dtype=float, device=self.device)
        self.det = wp.empty(len(session.cage_tets), dtype=float, device=self.device)
        self.contact_cap = wp.empty(self.n, dtype=float, device=self.device)
        self.live_pinned = wp.empty(count, dtype=int, device=self.device)
        self.live_ligament = wp.empty(count, dtype=float, device=self.device)
        self.anatomical_ligament = np.asarray(
            session.cage.get("live_ligament_w", session.cage_ligament_w[:self.n]), dtype=np.float32)
        self.outer_pinned = np.asarray(session.pinned[:self.n], dtype=bool).copy()
        # Only build separate per-pad collision BVHs when prisms were actually
        # split into disjoint components; a continuous body cage has no internal
        # pad seams to collide against itself.
        is_split = bool(session.cage.get("pad_components", 1) > 1)
        if is_split:
            pads = np.unique(session.cage_pad_id)
            pad_ids = np.searchsorted(pads, session.cage_pad_id).astype(np.int32)
        else:
            pads = np.array([0], dtype=np.int32)
            pad_ids = np.zeros(count, dtype=np.int32)
        self.owner = wp.array(pad_ids, dtype=int, device=self.device)
        self.pad_nodes = [np.flatnonzero(pad_ids == k) for k in range(len(pads))]
        self.meshes = []
        tets = session.cage_tets
        if is_split:
            for k in range(len(pads)):
                cells = tets[pad_ids[tets[:, 0]] == k]
                faces = np.concatenate((cells[:, [0, 2, 1]], cells[:, [0, 1, 3]], cells[:, [0, 3, 2]], cells[:, [1, 2, 3]]))
                if len(faces):
                    _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
                    surface = faces[counts[inverse] == 1]
                    mesh = wp.Mesh(points=self.q, indices=wp.array(surface.ravel(), dtype=wp.int32, device=self.device))
                else:
                    mesh = None
                self.meshes.append(mesh)
        else:
            self.meshes.append(None)
        self.ids = wp.array([m.id if m is not None else 0 for m in self.meshes], dtype=wp.uint64, device=self.device)
        self.bad_pad = wp.zeros(len(pads), dtype=int, device=self.device)
        self.low = wp.empty(len(pads), dtype=wp.vec3, device=self.device)
        self.high = wp.empty(len(pads), dtype=wp.vec3, device=self.device)

        @wp.kernel
        def predict(q: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                    rest: wp.array(dtype=wp.vec3), pinned: wp.array(dtype=int), ligament: wp.array(dtype=float),
                    normal: wp.array(dtype=wp.vec3), depth: wp.array(dtype=float), seed: wp.array(dtype=float),
                    n: int, gravity: wp.vec3, dt: float):
            i = wp.tid()
            prev[i] = q[i]
            if pinned[i] != 0:
                q[i] = rest[i]
                vel[i] = wp.vec3(0.0)
                return
            delta = q[i] - rest[i]
            axis = normal[i % n]
            radial = axis * wp.dot(delta, axis)
            tangent = delta - radial
            # Weight gravitational pull smoothly by local physical fat thickness
            # so thick belly/chest/flank/submental tissue slumps naturally while
            # thin lean regions stay taut against the underlying muscle wall.
            phys_t = wp.max(0.0, depth[i % n] - seed[i % n])
            mass_w = wp.clamp((phys_t - 0.0025) / 0.036, 0.0, 1.0)
            g_mag = wp.length(gravity)
            g_unit = wp.where(g_mag > 1e-6, gravity / wp.max(g_mag, 1e-6), wp.vec3(0.0, -1.0, 0.0))
            down_align = wp.clamp(wp.dot(axis, g_unit), 0.0, 1.0)
            # On downward-facing surfaces (underside of chin, jaw, breasts, upper arms),
            # gravity pulls radially along the normal; soften radial_k toward tangent_k
            # so hanging double-chins and soft pads actually droop downward under gravity.
            tangent_k = 78.0 + 110.0 * ligament[i]
            radial_k = 175.0 * (1.0 - 0.62 * down_align) + tangent_k * (0.62 * down_align)
            acceleration = gravity * mass_w - radial * radial_k - tangent * tangent_k
            speed = (vel[i] + acceleration * dt) * wp.exp(-5.5 * dt)
            speed *= wp.min(1.0, .25 / wp.max(wp.length(speed), 1e-6))
            q[i] = q[i] + speed * dt
            vel[i] = speed

        @wp.kernel
        def fair_displacement(q: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
                              edges: wp.array(dtype=wp.vec2i), pinned: wp.array(dtype=int),
                              acc: wp.array(dtype=wp.vec3), weight: wp.array(dtype=float)):
            k = wp.tid()
            e = edges[k]
            a = e[0]; b = e[1]
            da = q[a] - rest[a]
            db = q[b] - rest[b]
            diff = db - da
            if pinned[a] == 0:
                wp.atomic_add(acc, a, diff * 0.45)
                wp.atomic_add(weight, a, 1.0)
            if pinned[b] == 0:
                wp.atomic_add(acc, b, -diff * 0.45)
                wp.atomic_add(weight, b, 1.0)

        @wp.kernel
        def edges_project(q: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), edges: wp.array(dtype=wp.vec2i),
                          pinned: wp.array(dtype=int), n: int, g_dir: wp.vec3,
                          acc: wp.array(dtype=wp.vec3), weight: wp.array(dtype=float)):
            k = wp.tid()
            e = edges[k]
            a = e[0]; b = e[1]
            delta = q[b] - q[a]
            length = wp.length(delta)
            target = wp.length(rest[b] - rest[a])
            wa = wp.where(pinned[a] == 0, 1.0, 0.0)
            wb = wp.where(pinned[b] == 0, 1.0, 0.0)
            if wa + wb > 0.0 and length > 1e-7:
                stiff = 0.55
                # Radial prism column edges on downward-facing surfaces (submental chin,
                # underside of jaw/breasts) should allow compliant downward tensile sag
                # instead of locking hanging fat pads at a rigid fixed column length.
                if (a - b == n or b - a == n) and length > target:
                    outer = wp.min(a, b)
                    inner = wp.max(a, b)
                    col_dir = wp.normalize(q[outer] - q[inner])
                    down_hang = wp.clamp(wp.dot(col_dir, g_dir), 0.0, 1.0)
                    stiff = 0.55 * (1.0 - 0.78 * down_hang)
                correction = delta * wp.clamp((length-target) / length * stiff / (wa+wb), -.25, .25)
                if wa > 0.0:
                    wp.atomic_add(acc, a, correction)
                    wp.atomic_add(weight, a, 1.0)
                if wb > 0.0:
                    wp.atomic_add(acc, b, -correction)
                    wp.atomic_add(weight, b, 1.0)

        @wp.kernel
        def seam_project(q: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
                         pairs: wp.array(dtype=wp.vec2i), pinned: wp.array(dtype=int),
                         tension: float, acc: wp.array(dtype=wp.vec3), weight: wp.array(dtype=float)):
            k = wp.tid()
            p = pairs[k]
            a = p[0]; b = p[1]
            wa = wp.where(pinned[a] == 0, 1.0, 0.0)
            wb = wp.where(pinned[b] == 0, 1.0, 0.0)
            if wa + wb <= 0.0:
                return
            # Match tangential/gravity displacement across split pad interfaces
            # while preserving each pad's rest contact offset.
            da = q[a] - rest[a]
            db = q[b] - rest[b]
            diff = db - da
            stiff = 0.55 * tension / (tension + 0.4)
            step = diff * (stiff / (wa + wb))
            slen = wp.length(step)
            if slen > 0.0025:
                step = step * (0.0025 / slen)
            if wa > 0.0:
                wp.atomic_add(acc, a, step)
                wp.atomic_add(weight, a, 1.0)
            if wb > 0.0:
                wp.atomic_add(acc, b, -step)
                wp.atomic_add(weight, b, 1.0)

        @wp.kernel
        def membrane_project(q: wp.array(dtype=wp.vec3), edges: wp.array(dtype=wp.vec2i),
                             lengths: wp.array(dtype=float), seed: wp.array(dtype=float),
                             pinned: wp.array(dtype=int), n: int, tension: float,
                             acc: wp.array(dtype=wp.vec3), weight: wp.array(dtype=float)):
            k = wp.tid()
            edge = edges[k]
            a = edge[0]
            b = edge[1]
            # Evaluate the physical skin/fat envelope, excluding the
            # numerical seed thickness needed for non-singular tetrahedra.
            pa = q[a] - wp.normalize(q[a] - q[a+n]) * seed[a]
            pb = q[b] - wp.normalize(q[b] - q[b+n]) * seed[b]
            delta = pb - pa
            length = wp.length(delta)
            # Slack increases as skin becomes loose. Compression is free.
            target = lengths[k] * (1.0 + .06 / (tension + .1))
            wa = wp.where(pinned[a] == 0, 1.0, 0.0)
            wb = wp.where(pinned[b] == 0, 1.0, 0.0)
            if length > target and wa + wb > 0.0:
                stiffness = .85 * tension / (tension + .7)
                travel = wp.min(.002, stiffness * (length - target) / (wa + wb))
                correction = delta * (travel / wp.max(length, 1e-8))
                if wa > 0.0:
                    wp.atomic_add(acc, a, correction)
                    wp.atomic_add(weight, a, 1.0)
                if wb > 0.0:
                    wp.atomic_add(acc, b, -correction)
                    wp.atomic_add(weight, b, 1.0)

        @wp.kernel
        def volumes_project(q: wp.array(dtype=wp.vec3), tets: wp.array(dtype=wp.vec4i), target: wp.array(dtype=float),
                            pinned: wp.array(dtype=int), acc: wp.array(dtype=wp.vec3), weight: wp.array(dtype=float)):
            k = wp.tid()
            t = tets[k]
            a = t[0]; b = t[1]; c = t[2]; d = t[3]
            e1 = q[b]-q[a]; e2 = q[c]-q[a]; e3 = q[d]-q[a]
            gb = wp.cross(e2,e3); gc = wp.cross(e3,e1); gd = wp.cross(e1,e2); ga = -(gb+gc+gd)
            determinant = wp.dot(e1, gb)
            error = determinant - wp.clamp(determinant, .90 * target[k], 1.10 * target[k])
            wa = wp.where(pinned[a] == 0,1.0,0.0); wb = wp.where(pinned[b] == 0,1.0,0.0)
            wc = wp.where(pinned[c] == 0,1.0,0.0); wd = wp.where(pinned[d] == 0,1.0,0.0)
            denom = wa*wp.length_sq(ga)+wb*wp.length_sq(gb)+wc*wp.length_sq(gc)+wd*wp.length_sq(gd)
            if denom > 1e-18:
                lagrange = -.75 * error / denom
                for i in range(4):
                    v = t[i]
                    if pinned[v] == 0:
                        gradient = ga
                        if i == 1: gradient = gb
                        elif i == 2: gradient = gc
                        elif i == 3: gradient = gd
                        correction = gradient * lagrange
                        correction *= wp.min(1.0, .0015 / wp.max(wp.length(correction), 1e-8))
                        wp.atomic_add(acc, v, correction)
                        wp.atomic_add(weight, v, 1.0)

        @wp.kernel
        def apply(q: wp.array(dtype=wp.vec3), acc: wp.array(dtype=wp.vec3), weight: wp.array(dtype=float)):
            i = wp.tid()
            q[i] += acc[i] / wp.max(weight[i], 1.0)

        @wp.kernel
        def pad_contact(q: wp.array(dtype=wp.vec3), reference: wp.array(dtype=wp.vec3), pinned: wp.array(dtype=int),
                        ids: wp.array(dtype=wp.uint64), owner: wp.array(dtype=int), low: wp.array(dtype=wp.vec3),
                        high: wp.array(dtype=wp.vec3), acc: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            if pinned[i] != 0:
                acc[i] = wp.vec3(0.0)
                return
            p = q[i]
            push = wp.vec3(0.0)
            best = float(0.0)
            for j in range(ids.shape[0]):
                if j == owner[i] or ids[j] == wp.uint64(0):
                    continue
                lo = low[j]; hi = high[j]
                if p[0] < lo[0] or p[0] > hi[0] or p[1] < lo[1] or p[1] > hi[1] or p[2] < lo[2] or p[2] > hi[2]:
                    continue
                hit = wp.mesh_query_point_sign_normal(ids[j], p, .025)
                if hit.result:
                    surface = wp.mesh_eval_position(ids[j], hit.face, hit.u, hit.v)
                    distance = wp.length(p - surface)
                    error = .00025 - distance
                    direction = wp.normalize(p - surface)
                    if hit.sign < 0.0:
                        error = distance + .00025
                        direction = wp.normalize(surface - p)
                    if error > best:
                        best = error
                        push = direction * wp.min(error, .003)
            acc[i] = push

        @wp.kernel
        def contact_apply(q: wp.array(dtype=wp.vec3), correction: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            q[i] += correction[i]

        @wp.kernel
        def external_contact_project(
            q: wp.array(dtype=wp.vec3),
            prev: wp.array(dtype=wp.vec3),
            normal: wp.array(dtype=wp.vec3),
            seed: wp.array(dtype=float),
            ext_mesh: wp.uint64,
            pinned: wp.array(dtype=int),
            n: int,
            margin: float,
            acc: wp.array(dtype=wp.vec3),
            weight: wp.array(dtype=float),
        ):
            i = wp.tid()
            if i >= n or pinned[i] != 0 or ext_mesh == wp.uint64(0):
                return
            fascia = q[i + n]
            p = q[i]
            seg = p - fascia
            seg_len = wp.length(seg)
            if seg_len < 1e-6:
                return
            direction = seg / seg_len
            # 1. Fascia-to-outer ray barrier: cinches fat cleanly inside thin open
            #    belts/straps AND solid props while volumes_project creates spillover!
            inset = float(0.005)
            hit = wp.mesh_query_ray(ext_mesh, fascia - direction * inset, direction, seg_len + margin + inset)
            if hit.result:
                hit_dist = hit.t - inset
                if hit_dist >= -0.003:
                    allowed = wp.max(seed[i] * 0.95, hit_dist - margin)
                    if seg_len > allowed:
                        target = fascia + direction * allowed
                        w_c = float(6.0)
                        acc[i] += (target - p) * w_c
                        weight[i] += w_c
                        return
            # 2. Rim/grazing contact: catches gravity-sagging belly fat rolling onto a belt top edge
            qhit = wp.mesh_query_point_no_sign(ext_mesh, p, margin + 0.004)
            if qhit.result:
                cp = wp.mesh_eval_position(ext_mesh, qhit.face, qhit.u, qhit.v)
                diff = p - cp
                dist = wp.length(diff)
                if dist < margin:
                    push_dir = diff / wp.max(dist, 1e-6)
                    if dist < 1e-5:
                        prev_diff = prev[i] - cp
                        pl = wp.length(prev_diff)
                        push_dir = prev_diff / pl if pl > 1e-6 else -normal[i]
                    elif wp.dot(prev[i] - cp, push_dir) < 0.0:
                        push_dir = -push_dir
                    w_c = float(4.0)
                    acc[i] += push_dir * (margin - dist) * w_c
                    weight[i] += w_c

        @wp.kernel
        def external_contact_clamp(
            q: wp.array(dtype=wp.vec3),
            seed: wp.array(dtype=float),
            ext_mesh: wp.uint64,
            pinned: wp.array(dtype=int),
            n: int,
            margin: float,
        ):
            i = wp.tid()
            if i >= n or pinned[i] != 0 or ext_mesh == wp.uint64(0):
                return
            fascia = q[i + n]
            p = q[i]
            seg = p - fascia
            seg_len = wp.length(seg)
            if seg_len < 1e-6:
                return
            direction = seg / seg_len
            inset = float(0.005)
            hit = wp.mesh_query_ray(ext_mesh, fascia - direction * inset, direction, seg_len + margin + inset)
            if hit.result:
                hit_dist = hit.t - inset
                if hit_dist >= -0.003:
                    allowed = wp.max(seed[i] * 0.95, hit_dist - margin)
                    if seg_len > allowed:
                        q[i] = fascia + direction * allowed

        @wp.kernel
        def column_guard(q: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3),
                         depth: wp.array(dtype=float), seed: wp.array(dtype=float), cap: wp.array(dtype=float),
                         pinned: wp.array(dtype=int), n: int, inner_pass: int, g_dir: wp.vec3):
            i = wp.tid() + inner_pass*n
            if pinned[i] != 0:
                q[i] = rest[i]
                return
            if i >= n:
                j = i-n
                axis = normal[j]
                delta = q[i] - rest[i]
                axial = wp.dot(delta, axis)
                tangent = delta - axis * axial
                tangent *= wp.min(1.0, wp.min(.035, .75*depth[j]) / wp.max(wp.length(tangent), 1e-8))
                q[i] = rest[i] + axis * wp.clamp(axial, -.001, .006) + tangent
                return
            axis = normal[i]
            delta = q[i] - q[i+n]
            axial = wp.dot(delta, axis)
            tangent = delta - axis * axial
            tangent *= wp.min(1.0, wp.min(.085, .90*depth[i]) / wp.max(wp.length(tangent), 1e-8))
            down_hang = wp.clamp(wp.dot(axis, g_dir), 0.0, 1.0)
            cap_upper = wp.max(.95*seed[i], cap[i]+seed[i])
            lower = wp.min(wp.max(.95*seed[i], .55*depth[i]), cap_upper)
            # Allow downward-facing hanging pads (submental double chin, underside of jaw/breasts)
            # to elongate softly under gravity while keeping upward/horizontal walls bounded.
            hang_bonus = 0.025 + 0.022 * down_hang
            upper = wp.max(lower, wp.min(depth[i]+hang_bonus, cap_upper))
            q[i] = q[i+n] + axis * wp.clamp(axial, lower, upper) + tangent

        @wp.kernel
        def limit_step(q: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3), pinned: wp.array(dtype=int)):
            i = wp.tid()
            if pinned[i] == 0:
                travel = q[i] - prev[i]
                q[i] = prev[i] + travel * wp.min(1.0, .0025 / wp.max(wp.length(travel), 1e-8))

        @wp.kernel
        def mark_invalid(q: wp.array(dtype=wp.vec3), tets: wp.array(dtype=wp.vec4i), det: wp.array(dtype=float), bad: wp.array(dtype=int)):
            k = wp.tid()
            t = tets[k]
            value = wp.dot(q[t[1]]-q[t[0]], wp.cross(q[t[2]]-q[t[0]], q[t[3]]-q[t[0]]))
            if value < .15 * det[k] or value > 5.0 * det[k] or not wp.isfinite(value):
                for j in range(4):
                    wp.atomic_max(bad, t[j], 1)

        @wp.kernel
        def restore(q: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3), bad: wp.array(dtype=int)):
            i = wp.tid()
            if bad[i] != 0:
                q[i] = prev[i]

        @wp.kernel
        def mark_invalid_pad(q: wp.array(dtype=wp.vec3), tets: wp.array(dtype=wp.vec4i), det: wp.array(dtype=float),
                             owner: wp.array(dtype=int), bad: wp.array(dtype=int)):
            k = wp.tid()
            t = tets[k]
            value = wp.dot(q[t[1]]-q[t[0]], wp.cross(q[t[2]]-q[t[0]], q[t[3]]-q[t[0]]))
            if value < .15 * det[k] or value > 4.0 * det[k] or not wp.isfinite(value):
                wp.atomic_max(bad, owner[t[0]], 1)

        @wp.kernel
        def restore_pad(q: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3),
                        owner: wp.array(dtype=int), bad: wp.array(dtype=int)):
            i = wp.tid()
            if bad[owner[i]] != 0:
                q[i] = prev[i]

        @wp.kernel
        def finish(q: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), pinned: wp.array(dtype=int), dt: float):
            i = wp.tid()
            speed = (q[i]-prev[i])/dt
            speed *= wp.min(1.0, .35/wp.max(wp.length(speed),1e-8))
            if pinned[i] != 0:
                speed = wp.vec3(0.0)
            vel[i] = speed

        @wp.kernel
        def preview_surface(q: wp.array(dtype=wp.vec3), depth: wp.array(dtype=float), seed: wp.array(dtype=float),
                            n: int, points: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            if i >= n:
                points[i] = q[i]
                return
            column = q[i] - q[i+n]
            length = wp.length(column)
            physical = wp.max(0.0, length-seed[i])
            if depth[i]-seed[i] <= .0005:
                physical = 0.0
            points[i] = q[i+n] + column * physical / wp.max(length, 1e-8)

        @wp.kernel
        def preview_face_normals(points: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i), normals: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            t = faces[i]
            normal = wp.cross(points[t[1]]-points[t[0]], points[t[2]]-points[t[0]])
            wp.atomic_add(normals, t[0], normal)
            wp.atomic_add(normals, t[1], normal)
            wp.atomic_add(normals, t[2], normal)

        @wp.kernel
        def preview_normalize(normals: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            value = normals[i]
            if wp.length_sq(value) > 1e-16:
                normals[i] = wp.normalize(value)
            else:
                normals[i] = wp.vec3(0.0,1.0,0.0)

        self.preview_surface = preview_surface
        self.preview_face_normals = preview_face_normals
        self.preview_normalize = preview_normalize
        self.predict = predict
        self.fair_displacement = fair_displacement
        self.edges_project = edges_project
        self.volumes_project = volumes_project
        self.membrane_project = membrane_project
        self.seam_project = seam_project
        self.apply = apply
        self.pad_contact = pad_contact
        self.contact_apply = contact_apply
        self.external_contact_project = external_contact_project
        self.external_contact_clamp = external_contact_clamp
        self.column_guard = column_guard
        self.limit_step = limit_step
        self.mark_invalid = mark_invalid
        self.restore = restore
        self.mark_invalid_pad = mark_invalid_pad
        self.restore_pad = restore_pad
        self.finish = finish

    def step(self, session, dt, substeps):
        wp = self.wp
        state = session.state_0
        wp.copy(self.q, state.particle_q)
        wp.copy(self.velocity, state.particle_qd)
        if self.target is not session._fat_target_rest:
            self.target = session._fat_target_rest
            self.reference.assign(self.target)
            self.depth.assign((session._fat_target_depth + session.cage["fat_seed_depth"]).astype(np.float32))
            self.det.assign(session._conforming_rest_det.astype(np.float32))
            # Keep the deep muscular fascia layer anchored to the abdominal/limb
            # muscle wall so subcutaneous fat drapes coherently over it rather
            # than letting the whole fascia sheet melt downward.
            fascia_pin = np.ones(self.n, dtype=bool)
            self.live_pinned.assign(np.concatenate((self.outer_pinned, fascia_pin)).astype(np.int32))
            # Anatomical ligaments are compliant; artificial pad seam weights
            # only serve the static rest-shape solver.
            self.live_ligament.assign(np.concatenate((self.anatomical_ligament,
                np.maximum(self.anatomical_ligament, .12))).astype(np.float32))
            self.low.assign(np.asarray([self.target[nodes].min(axis=0)-.15 for nodes in self.pad_nodes], dtype=np.float32))
            self.high.assign(np.asarray([self.target[nodes].max(axis=0)+.15 for nodes in self.pad_nodes], dtype=np.float32))
        cap = session._fat_contact_limit
        if not hasattr(self, "_contact_cap_source") or self._contact_cap_source is not cap:
            self._contact_cap_source = cap
            self.contact_cap.assign(np.full(self.n, session._fat_max_depth, dtype=np.float32) if cap is None else cap.astype(np.float32))
        gravity = wp.vec3(*map(float, session._g_dir * session._gravity_strength * 9.81))
        direction = wp.vec3(*map(float, session._g_dir))
        pinned = self.live_pinned
        tension = float(session._skin_tension)
        ext_mesh_id = int(getattr(session, "_external_collider_mesh_id", 0) or 0)
        ext_margin = float(getattr(session, "_external_collider_margin", 0.002))
        for _ in range(substeps):
            wp.launch(self.predict, dim=len(self.q), inputs=[self.q, self.previous, self.velocity, self.reference, pinned,
                      self.live_ligament, self.normals, self.depth, self.seed, self.n, gravity, dt], device=self.device)
            for _ in range(4):
                self.acc.zero_(); self.weight.zero_()
                wp.launch(self.edges_project, dim=len(self.edges), inputs=[self.q,self.reference,self.edges,pinned,self.n,direction,self.acc,self.weight], device=self.device)
                wp.launch(self.volumes_project, dim=len(self.tets), inputs=[self.q,self.tets,self.det,pinned,self.acc,self.weight], device=self.device)
                wp.launch(self.fair_displacement, dim=len(self.edges), inputs=[self.q,self.reference,self.edges,pinned,self.acc,self.weight], device=self.device)
                if len(self.membrane_edges):
                    wp.launch(self.membrane_project, dim=len(self.membrane_edges), inputs=[
                        self.q, self.membrane_edges, self.membrane_lengths, self.seed,
                        pinned, self.n, tension, self.acc, self.weight], device=self.device)
                if len(self.seam_pairs):
                    wp.launch(self.seam_project, dim=len(self.seam_pairs), inputs=[
                        self.q, self.reference, self.seam_pairs, pinned,
                        tension, self.acc, self.weight], device=self.device)
                if ext_mesh_id != 0:
                    wp.launch(
                        self.external_contact_project,
                        dim=self.n,
                        inputs=[self.q, self.previous, self.normals, self.seed, ext_mesh_id, pinned, self.n, ext_margin, self.acc, self.weight],
                        device=self.device,
                    )
                wp.launch(self.apply, dim=len(self.q), inputs=[self.q,self.acc,self.weight], device=self.device)
            has_split_meshes = any(mesh is not None for mesh in self.meshes)
            if has_split_meshes:
                for mesh in self.meshes:
                    if mesh is not None:
                        mesh.refit()
                wp.launch(self.pad_contact, dim=len(self.q), inputs=[self.q,self.reference,pinned,self.ids,self.owner,self.low,self.high,self.acc], device=self.device)
                wp.launch(self.contact_apply, dim=len(self.q), inputs=[self.q,self.acc], device=self.device)
            wp.launch(session._k_bone_lig, dim=len(self.q), inputs=[self.q,self.reference,pinned,self.live_ligament,
                      session._cage_bone_p_wp,session._cage_bone_n_wp,session._skull_ctrs_wp,session._skull_inv_r_wp,
                      session._n_skull_prims,session._anatomical_bone_mesh_id,session._anatomical_muscle_mesh_id,direction,.12], device=self.device)
            wp.launch(self.column_guard, dim=self.n, inputs=[self.q,self.reference,self.normals,self.depth,self.seed,self.contact_cap,pinned,self.n,1,direction], device=self.device)
            wp.launch(self.column_guard, dim=self.n, inputs=[self.q,self.reference,self.normals,self.depth,self.seed,self.contact_cap,pinned,self.n,0,direction], device=self.device)
            if ext_mesh_id != 0:
                wp.launch(
                    self.external_contact_clamp,
                    dim=self.n,
                    inputs=[self.q, self.seed, ext_mesh_id, pinned, self.n, ext_margin],
                    device=self.device,
                )
            wp.launch(self.limit_step, dim=len(self.q), inputs=[self.q,self.previous,pinned], device=self.device)
            for _ in range(5 if not has_split_meshes else 3):
                self.bad.zero_()
                wp.launch(self.mark_invalid, dim=len(self.tets), inputs=[self.q,self.tets,self.det,self.bad], device=self.device)
                wp.launch(self.restore, dim=len(self.q), inputs=[self.q,self.previous,self.bad], device=self.device)
            if has_split_meshes:
                self.bad_pad.zero_()
                wp.launch(self.mark_invalid_pad, dim=len(self.tets), inputs=[self.q,self.tets,self.det,self.owner,self.bad_pad], device=self.device)
                wp.launch(self.restore_pad, dim=len(self.q), inputs=[self.q,self.previous,self.owner,self.bad_pad], device=self.device)
            # Re-evaluate remaining invalid tets AFTER GPU restoration so a single
            # already-restored tet never triggers a full-body CPU rollback in _advance_live_fat.
            self.bad.zero_()
            wp.launch(self.mark_invalid, dim=len(self.tets), inputs=[self.q,self.tets,self.det,self.bad], device=self.device)
            wp.launch(self.finish, dim=len(self.q), inputs=[self.q,self.previous,self.velocity,pinned,dt], device=self.device)
        wp.copy(state.particle_q, self.q)
        wp.copy(state.particle_qd, self.velocity)

    def preview_buffers(self, triangles):
        """Produce shaded fat vertices directly on GPU for the live RTX upload."""
        wp = self.wp
        if getattr(self, "_preview_triangles", None) is not triangles:
            self._preview_triangles = triangles
            self._preview_faces = wp.array(np.asarray(triangles, dtype=np.int32).reshape(-1, 3), dtype=wp.vec3i, device=self.device)
            self._preview_points = wp.empty_like(self.q)
            self._preview_normals = wp.zeros_like(self.q)
        wp.launch(self.preview_surface, dim=len(self.q), inputs=[self.q,self.depth,self.seed,self.n,self._preview_points], device=self.device)
        self._preview_normals.zero_()
        wp.launch(self.preview_face_normals, dim=len(self._preview_faces), inputs=[self._preview_points,self._preview_faces,self._preview_normals], device=self.device)
        wp.launch(self.preview_normalize, dim=len(self.q), inputs=[self._preview_normals], device=self.device)
        return self._preview_points, self._preview_normals
