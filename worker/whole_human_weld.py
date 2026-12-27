"""Virtual in-memory welding of multi-part MetaHuman characters (Body + Head).

Keeps source USD meshes (`body_lod0_mesh_0` and `head_lod0_mesh_0`) completely
separate and non-destructive on disk/stage while welding their coincident open
neck boundary loop in memory so anatomy fitting, tissue cages, and skin
stretching operate across one seamless whole-human surface with zero neck seam.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def find_open_boundary_vertices(tris: np.ndarray, n_verts: int) -> np.ndarray:
    """Return sorted unique vertex indices lying on open boundary edges (count == 1)."""
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    if len(t) == 0 or n_verts <= 0:
        return np.empty(0, dtype=np.int32)
    e01 = np.sort(t[:, [0, 1]], axis=1)
    e12 = np.sort(t[:, [1, 2]], axis=1)
    e20 = np.sort(t[:, [2, 0]], axis=1)
    edges = np.concatenate((e01, e12, e20), axis=0)
    keys = edges[:, 0].astype(np.int64) * np.int64(n_verts) + edges[:, 1].astype(np.int64)
    uniq_keys, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq_keys[counts == 1]
    if len(bnd_keys) == 0:
        return np.empty(0, dtype=np.int32)
    a = (bnd_keys // np.int64(n_verts)).astype(np.int32)
    b = (bnd_keys % np.int64(n_verts)).astype(np.int32)
    return np.unique(np.concatenate((a, b))).astype(np.int32)


def _recompute_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(pos, dtype=np.float32)
    t = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    if len(t) == 0:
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


@dataclass
class WeldedMeshMap:
    """Bijective mapping between separate body/head USD meshes and one welded mesh."""

    n_body: int
    n_head: int
    n_welded: int
    n_seam: int
    body_map: np.ndarray          # (n_body,) int32 -> welded vertex index
    head_map: np.ndarray          # (n_head,) int32 -> welded vertex index
    seam_body_idx: np.ndarray     # (n_seam,) int32 body vertex indices on seam
    seam_head_idx: np.ndarray     # (n_seam,) int32 head vertex indices on seam
    seam_mask: np.ndarray         # (n_welded,) bool True on welded seam ring
    head_only_mask: np.ndarray    # (n_welded,) bool True on non-seam head vertices
    head_mask: np.ndarray         # (n_welded,) bool True on all head vertices (incl. seam)
    welded_rest: np.ndarray       # (n_welded, 3) float32
    welded_tris: np.ndarray       # (F_body + F_head, 3) int32
    welded_normals: np.ndarray    # (n_welded, 3) float32

    def split(self, welded_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split a per-welded-vertex array back to `(body_arr, head_arr)`."""
        arr = np.asarray(welded_arr)
        return arr[self.body_map].copy(), arr[self.head_map].copy()

    def merge(self, body_arr: np.ndarray, head_arr: np.ndarray) -> np.ndarray:
        """Merge `(body_arr, head_arr)` into one welded array, averaging seam vertices."""
        b = np.asarray(body_arr)
        h = np.asarray(head_arr)
        out = np.empty((self.n_welded,) + b.shape[1:], dtype=b.dtype)
        out[self.body_map] = b
        non_seam_head = np.ones(self.n_head, dtype=bool)
        non_seam_head[self.seam_head_idx] = False
        out[self.head_map[non_seam_head]] = h[non_seam_head]
        if self.n_seam > 0:
            if np.issubdtype(out.dtype, np.floating):
                out[self.seam_body_idx] = 0.5 * (b[self.seam_body_idx] + h[self.seam_head_idx])
            else:
                out[self.seam_body_idx] = b[self.seam_body_idx]
        return out


def build_welded_mesh_map(
    body_rest: np.ndarray,
    body_tris: np.ndarray,
    head_rest: np.ndarray,
    head_tris: np.ndarray,
    *,
    tol: float = 0.002,
    min_seam_verts: int = 12,
) -> WeldedMeshMap | None:
    """Detect coincident open neck boundary loops and return a virtual weld map."""
    b_pts = np.asarray(body_rest, dtype=np.float32)
    h_pts = np.asarray(head_rest, dtype=np.float32)
    b_tris = np.asarray(body_tris, dtype=np.int32).reshape(-1, 3)
    h_tris = np.asarray(head_tris, dtype=np.int32).reshape(-1, 3)
    n_body = len(b_pts)
    n_head = len(h_pts)
    if n_body < 8 or n_head < 8 or len(b_tris) == 0 or len(h_tris) == 0:
        return None

    b_bnd = find_open_boundary_vertices(b_tris, n_body)
    h_bnd = find_open_boundary_vertices(h_tris, n_head)
    if len(b_bnd) < min_seam_verts or len(h_bnd) < min_seam_verts:
        return None

    # Pair closest open boundary vertices within tolerance (1-to-1)
    diff = b_pts[b_bnd][:, None, :].astype(np.float64) - h_pts[h_bnd][None, :, :].astype(np.float64)
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    tol2 = float(tol) * float(tol)

    # Sort candidate pairs within tolerance by ascending distance for exact 1-to-1 matching
    bi_cand, hi_cand = np.nonzero(d2 <= tol2)
    if len(bi_cand) < min_seam_verts:
        return None
    order = np.argsort(d2[bi_cand, hi_cand])
    used_b = np.zeros(len(b_bnd), dtype=bool)
    used_h = np.zeros(len(h_bnd), dtype=bool)
    seam_b_list = []
    seam_h_list = []
    for k in order:
        bi = int(bi_cand[k])
        hi = int(hi_cand[k])
        if used_b[bi] or used_h[hi]:
            continue
        used_b[bi] = True
        used_h[hi] = True
        seam_b_list.append(int(b_bnd[bi]))
        seam_h_list.append(int(h_bnd[hi]))

    n_seam = len(seam_b_list)
    if n_seam < min_seam_verts:
        return None

    seam_body_idx = np.asarray(seam_b_list, dtype=np.int32)
    seam_head_idx = np.asarray(seam_h_list, dtype=np.int32)

    body_map = np.arange(n_body, dtype=np.int32)
    head_map = np.full(n_head, -1, dtype=np.int32)
    head_map[seam_head_idx] = seam_body_idx
    unmapped_head = np.flatnonzero(head_map < 0)
    n_welded = n_body + len(unmapped_head)
    head_map[unmapped_head] = np.arange(n_body, n_welded, dtype=np.int32)

    welded_rest = np.empty((n_welded, 3), dtype=np.float32)
    welded_rest[:n_body] = b_pts
    welded_rest[n_body:] = h_pts[unmapped_head]
    welded_rest[seam_body_idx] = 0.5 * (b_pts[seam_body_idx] + h_pts[seam_head_idx])

    welded_tris = np.vstack((b_tris, head_map[h_tris])).astype(np.int32)
    welded_normals = _recompute_normals(welded_rest, welded_tris)

    seam_mask = np.zeros(n_welded, dtype=bool)
    seam_mask[seam_body_idx] = True
    head_only_mask = np.zeros(n_welded, dtype=bool)
    head_only_mask[n_body:] = True
    head_mask = head_only_mask | seam_mask

    return WeldedMeshMap(
        n_body=n_body,
        n_head=n_head,
        n_welded=n_welded,
        n_seam=n_seam,
        body_map=body_map,
        head_map=head_map,
        seam_body_idx=seam_body_idx,
        seam_head_idx=seam_head_idx,
        seam_mask=seam_mask,
        head_only_mask=head_only_mask,
        head_mask=head_mask,
        welded_rest=welded_rest,
        welded_tris=welded_tris,
        welded_normals=welded_normals,
    )


def build_whole_human_atlas(weld: WeldedMeshMap, body_atlas, head_atlas):
    """Merge a body FaceAtlas and a head FaceAtlas across a WeldedMeshMap."""
    from anatomy_brush import FaceAtlas

    n_w = weld.n_welded

    def _merge_1d(b_arr, h_arr, default=0.0):
        b = (
            np.asarray(b_arr, dtype=np.float32)
            if b_arr is not None
            else np.full(weld.n_body, default, dtype=np.float32)
        )
        h = (
            np.asarray(h_arr, dtype=np.float32)
            if h_arr is not None
            else np.full(weld.n_head, default, dtype=np.float32)
        )
        return weld.merge(b, h).astype(np.float32)

    # Regions (N, 3): col 0 = overall fat eligibility, col 1 = jaw, col 2 = chin
    b_reg = np.asarray(body_atlas.regions, dtype=np.float32)
    h_reg = np.asarray(head_atlas.regions, dtype=np.float32)
    h_neck = (
        np.asarray(head_atlas.neck_fat, dtype=np.float32)
        if head_atlas.neck_fat is not None
        else np.zeros(weld.n_head, dtype=np.float32)
    )
    h_fat_all = np.clip(np.maximum(h_reg.max(axis=1), h_neck), 0.0, 1.0).astype(np.float32)
    regions = np.zeros((n_w, 3), dtype=np.float32)
    regions[:, 0] = _merge_1d(b_reg[:, 0], h_fat_all, 0.0)
    regions[:, 1] = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_reg[:, 1], 0.0)
    regions[:, 2] = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_reg[:, 2], 0.0)

    # Protection: preserve head eyelid/lip/eyelash protection, zero on body & neck seam
    prot = _merge_1d(body_atlas.protection, head_atlas.protection, 0.0)
    prot[weld.seam_mask] = 0.0

    # Bone, cartilage, ligament, tissue depth
    bone = _merge_1d(body_atlas.bone, head_atlas.bone, 0.0)
    cartilage = _merge_1d(body_atlas.cartilage, head_atlas.cartilage, 0.0)
    ligament = _merge_1d(body_atlas.ligament, head_atlas.ligament, 0.0)
    depth = _merge_1d(body_atlas.depth, head_atlas.depth, 0.008)
    neck_fat = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_neck, 0.0)
    nasal_bone = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), head_atlas.nasal_bone, 0.0)

    # Combine body fat pads + 4 facial/neck fat pads, merging body `neck_collar` into
    # `face_neck` so anterior/lateral/posterior neck fat flows seamlessly across the weld seam.
    b_pads = getattr(body_atlas, "fat_pads", None)
    b_pad_names = list(getattr(body_atlas, "fat_pad_names", None) or [])
    n_bp_raw = b_pads.shape[1] if (b_pads is not None and b_pads.ndim == 2) else 0
    b_neck_col_idx = b_pad_names.index("neck_collar") if "neck_collar" in b_pad_names else -1
    b_neck_collar = (
        b_pads[:, b_neck_col_idx].astype(np.float32)
        if (b_neck_col_idx >= 0 and b_neck_col_idx < n_bp_raw)
        else np.zeros(weld.n_body, dtype=np.float32)
    )
    kept_b_indices = [j for j in range(n_bp_raw) if j != b_neck_col_idx]
    kept_b_names = [b_pad_names[j] for j in kept_b_indices]
    n_bp = len(kept_b_indices)
    face_pad_names = ["face_cheek", "face_jaw", "face_chin", "face_neck"]
    fat_pad_names = kept_b_names + face_pad_names
    fat_pads = np.zeros((n_w, n_bp + 4), dtype=np.float32)
    if n_bp > 0:
        for dst_j, src_j in enumerate(kept_b_indices):
            fat_pads[:, dst_j] = _merge_1d(b_pads[:, src_j], np.zeros(weld.n_head, dtype=np.float32), 0.0)
    fat_pads[:, n_bp + 0] = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_reg[:, 0], 0.0)
    fat_pads[:, n_bp + 1] = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_reg[:, 1], 0.0)
    fat_pads[:, n_bp + 2] = _merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_reg[:, 2], 0.0)
    fat_pads[:, n_bp + 3] = _merge_1d(b_neck_collar, h_neck, 0.0)
    neck_fat = fat_pads[:, n_bp + 3].copy()

    # Combine compartments & axes from both body and head
    b_comp = np.asarray(body_atlas.compartments, dtype=np.float32)
    h_comp = np.asarray(head_atlas.compartments, dtype=np.float32)
    n_bc = b_comp.shape[1] if b_comp.ndim == 2 else 0
    n_hc = h_comp.shape[1] if h_comp.ndim == 2 else 0
    compartments = np.zeros((n_w, n_bc + n_hc), dtype=np.float32)
    if n_bc > 0:
        compartments[weld.body_map, :n_bc] = b_comp
    if n_hc > 0:
        non_seam_h = np.ones(weld.n_head, dtype=bool)
        non_seam_h[weld.seam_head_idx] = False
        compartments[weld.head_map[non_seam_h], n_bc:] = h_comp[non_seam_h]
        compartments[weld.seam_body_idx, n_bc:] = 0.5 * h_comp[weld.seam_head_idx]

    b_axes = np.asarray(body_atlas.axes, dtype=np.float32).reshape(-1, 3)
    h_axes = np.asarray(head_atlas.axes, dtype=np.float32).reshape(-1, 3)
    axes = np.vstack((b_axes, h_axes)).astype(np.float32) if (len(b_axes) and len(h_axes)) else (b_axes if len(b_axes) else h_axes)

    b_kinds = list(body_atlas.compartment_kinds or (["fusiform"] * n_bc))
    h_kinds = list(head_atlas.compartment_kinds or (["sheet"] * n_hc))
    compartment_kinds = b_kinds + h_kinds

    b_att = body_atlas.attachment_weights
    h_att = head_atlas.attachment_weights
    attachment_weights = None
    if b_att is not None or h_att is not None:
        b_att_arr = np.asarray(b_att, dtype=np.float32) if b_att is not None else np.ones((weld.n_body, n_bc), dtype=np.float32)
        h_att_arr = np.asarray(h_att, dtype=np.float32) if h_att is not None else np.ones((weld.n_head, n_hc), dtype=np.float32)
        if b_att_arr.ndim == 2 and b_att_arr.shape[0] != weld.n_body and b_att_arr.shape[1] == weld.n_body:
            b_att_arr = b_att_arr.T
        if h_att_arr.ndim == 2 and h_att_arr.shape[0] != weld.n_head and h_att_arr.shape[1] == weld.n_head:
            h_att_arr = h_att_arr.T
        att_cols = []
        for k in range(n_bc):
            att_cols.append(_merge_1d(b_att_arr[:, k], np.zeros(weld.n_head, dtype=np.float32), 0.0))
        for k in range(n_hc):
            att_cols.append(_merge_1d(np.zeros(weld.n_body, dtype=np.float32), h_att_arr[:, k], 0.0))
        attachment_weights = np.column_stack(att_cols).astype(np.float32) if att_cols else None

    # Merge joint frames so both body landmarks (pelvis..foot/hand) AND facial landmarks
    # (facial_l_eye, facial_r_eye, facial_c_jaw, facial_c_chin, head, neck_02) are available.
    merged_joints = {}
    if body_atlas.joint_frames:
        merged_joints.update(body_atlas.joint_frames)
    if head_atlas.joint_frames:
        merged_joints.update(head_atlas.joint_frames)

    return FaceAtlas(
        rest=weld.welded_rest.copy(),
        normals=weld.welded_normals.copy(),
        regions=regions,
        compartments=compartments,
        axes=axes,
        depth=depth,
        protection=prot,
        attachment_weights=attachment_weights,
        cartilage=cartilage,
        bone=bone,
        neck_fat=neck_fat,
        compartment_kinds=compartment_kinds,
        ligament=ligament,
        nasal_bone=nasal_bone,
        joint_frames=merged_joints,
        triangles=weld.welded_tris.copy(),
        is_body=True,
        fat_pads=fat_pads,
        fat_pad_names=fat_pad_names,
        head_vertex_mask=weld.head_only_mask.copy(),
        head_sub_atlas=head_atlas,
        weld_map=weld,
    )
