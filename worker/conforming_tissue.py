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


def build_conforming_prism_tet_cage(
    skin_rest: np.ndarray,
    skin_normals: np.ndarray,
    skin_tris: np.ndarray,
    skin_depth: np.ndarray,
    *,
    skin_protection: np.ndarray | None = None,
    skin_fat_weight: np.ndarray | None = None,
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
        target_nodes = 3600 if is_body else 2400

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

    # Aggregate tissue depth per proxy node and smooth gently
    min_thick = 0.0030 if is_body else 0.0020
    max_thick = 0.055 if is_body else 0.026
    fine_d = np.clip(np.asarray(skin_depth, dtype=np.float64), min_thick, max_thick)
    p_depth = np.bincount(v2c, weights=fine_d, minlength=n_p) / c_counts
    # Cap thickness relative to local proxy edge length so thin digits/ears never invert prisms
    if len(ev0) > 0:
        e_len = np.linalg.norm(outer_pos[ev1] - outer_pos[ev0], axis=1)
        mean_elen = np.bincount(p_ea, weights=np.concatenate([e_len, e_len]), minlength=n_p) / p_deg
        p_depth = np.minimum(p_depth, np.maximum(mean_elen * 2.1, min_thick * 1.5))
    for _ in range(2):
        p_depth = 0.55 * p_depth + 0.45 * (np.bincount(p_ea, weights=p_depth[p_eb], minlength=n_p) / p_deg)
    p_depth = np.clip(p_depth, min_thick, max_thick)

    # Iteratively relax prism depth wherever high concavity would invert any of the 3 prism tets
    raw_tets = _prism_to_tets(ptris, n_p)
    for _ in range(5):
        inner_pos = outer_pos - outer_nrm * p_depth[:, None]
        cage_verts = np.vstack((outer_pos, inner_pos))
        p0 = cage_verts[raw_tets[:, 0]]
        e1 = cage_verts[raw_tets[:, 1]] - p0
        e2 = cage_verts[raw_tets[:, 2]] - p0
        e3 = cage_verts[raw_tets[:, 3]] - p0
        # Flip convention: _prism_to_tets uses inward extrude, check signed volume
        det = np.einsum("ij,ij->i", e1, np.cross(e2, e3))
        # Ensure majority sign is positive on pass 0
        if float(np.median(det)) < 0.0:
            raw_tets[:, 1], raw_tets[:, 2] = raw_tets[:, 2].copy(), raw_tets[:, 1].copy()
            e1 = cage_verts[raw_tets[:, 1]] - cage_verts[raw_tets[:, 0]]
            e2 = cage_verts[raw_tets[:, 2]] - cage_verts[raw_tets[:, 0]]
            e3 = cage_verts[raw_tets[:, 3]] - cage_verts[raw_tets[:, 0]]
            det = np.einsum("ij,ij->i", e1, np.cross(e2, e3))
        bad_t = det <= 1e-13
        if not np.any(bad_t):
            break
        bad_v = np.unique(raw_tets[bad_t].ravel() % n_p)
        p_depth[bad_v] = np.maximum(p_depth[bad_v] * 0.65, 0.0012)

    inner_pos = outer_pos - outer_nrm * p_depth[:, None]
    cage_verts = np.vstack((outer_pos, inner_pos))
    p0 = cage_verts[raw_tets[:, 0]]
    det = np.einsum(
        "ij,ij->i",
        cage_verts[raw_tets[:, 1]] - p0,
        np.cross(cage_verts[raw_tets[:, 2]] - p0, cage_verts[raw_tets[:, 3]] - p0),
    )
    neg = det < 0.0
    if np.any(neg):
        raw_tets[neg, 1], raw_tets[neg, 2] = raw_tets[neg, 2].copy(), raw_tets[neg, 1].copy()
        p0 = cage_verts[raw_tets[:, 0]]
        det = np.einsum(
            "ij,ij->i",
            cage_verts[raw_tets[:, 1]] - p0,
            np.cross(cage_verts[raw_tets[:, 2]] - p0, cage_verts[raw_tets[:, 3]] - p0),
        )
    valid_t = np.isfinite(det) & (det > 1e-14)
    cage_tets = raw_tets[valid_t].astype(np.int32)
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

    return {
        "is_conforming": True,
        "n_proxy": n_p,
        "proxy_tris": ptris.astype(np.int32),
        "proxy_depth": p_depth.astype(np.float32),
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
