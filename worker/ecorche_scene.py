"""Ziva-style Option C watertight écorché generator & external USD/OBJ loader.

Builds or loads separate, clean, closed anatomical meshes:
  - Rigid bone bodies (cranium, nasal bone, L/R zygomatic arches, mandible)
  - Separate muscle tetrahedral bodies (anchored at bone origin/insertion)
  - Separate fat-pad tetrahedral bodies (L/R malar, L/R buccal/jowl, submental)

Because each anatomical structure is a clean closed volume (never a coarse voxel
grid bridging across thin MetaHuman eyelids or nostrils), the independent high-res
skin shell drapes smoothly over the union with zero tearing by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
import numpy as np


@dataclass
class EcorcheBody:
    name: str
    kind: str  # "bone" | "muscle" | "fat" | "cartilage"
    verts: np.ndarray  # (V, 3) float32
    tris: np.ndarray  # (F, 3) int32
    tets: np.ndarray | None = None  # (T, 4) int32 positive-volume tetrahedra
    pad_id: int = -1
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    radii: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float32))
    fiber_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0], dtype=np.float32))
    rest_verts: np.ndarray | None = None
    half_len: float = 0.02
    muscle_scale: float = 1.0
    is_external: bool = False
    is_registered: bool = False
    attachment_weights: np.ndarray | None = None


def _make_octa_tet_ellipsoid(center: np.ndarray, radii: np.ndarray, subdivisions: int = 1):
    """Build a clean, closed, positive-volume tetrahedralized ellipsoid.

    Starts from a unit octahedron, subdivides the surface triangles `subdivisions`
    times (projecting onto the unit sphere), then connects every surface triangle
    to the center vertex to form `F` positive-volume tetrahedra.
    """
    verts = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    tris = [
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ]
    for _ in range(subdivisions):
        mid_cache = {}
        new_tris = []

        def _mid(a, b):
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            pa = np.asarray(verts[a], dtype=np.float64)
            pb = np.asarray(verts[b], dtype=np.float64)
            m = pa + pb
            ml = float(np.linalg.norm(m))
            m = (m / ml) if ml > 1e-8 else pa
            idx = len(verts)
            verts.append(m.tolist())
            mid_cache[key] = idx
            return idx

        for a, b, c in tris:
            ab = _mid(a, b)
            bc = _mid(b, c)
            ca = _mid(c, a)
            new_tris.extend([
                [a, ab, ca],
                [b, bc, ab],
                [c, ca, bc],
                [ab, bc, ca],
            ])
        tris = new_tris

    surf_v = np.asarray(verts, dtype=np.float32)
    surf_t = np.asarray(tris, dtype=np.int32)
    # Add center vertex at index len(surf_v) and build positive-volume tets (a, b, c, center)
    ctr_idx = len(surf_v)
    all_v = np.vstack((surf_v * radii[None, :] + center[None, :], center[None, :])).astype(np.float32)
    tets = np.column_stack((surf_t[:, 0], surf_t[:, 1], surf_t[:, 2], np.full(len(surf_t), ctr_idx, dtype=np.int32)))

    # Ensure strictly positive signed volume for every tet
    v0 = all_v[tets[:, 0]]
    vol = np.einsum(
        "ij,ij->i",
        np.cross(all_v[tets[:, 1]] - v0, all_v[tets[:, 2]] - v0),
        all_v[tets[:, 3]] - v0,
    )
    neg = vol < 0.0
    if np.any(neg):
        tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()

    return all_v, surf_t, tets.astype(np.int32)


def build_procedural_ecorche(atlas) -> list[EcorcheBody]:
    """Generate clean, watertight, landmark-fitted écorché bodies from a FaceAtlas."""
    pts = np.asarray(atlas.rest, dtype=np.float32)
    nrms = np.asarray(atlas.normals, dtype=np.float32)
    depth = np.maximum(np.asarray(atlas.depth, dtype=np.float32), 0.004)
    extent = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    bodies: list[EcorcheBody] = []

    def _fit_body(name: str, kind: str, mask: np.ndarray, *, pad_id: int = -1, inset_frac: float = 0.5, scale: float = 0.85, subdiv: int = 1, axis=None):
        if mask is None or int(np.sum(mask)) < 4:
            return
        sub = pts[mask] - nrms[mask] * (depth[mask] * inset_frac)[:, None]
        ctr = sub.mean(axis=0).astype(np.float32)
        rad = np.maximum(np.percentile(np.abs(sub - ctr[None, :]), 82, axis=0) * scale, 0.005).astype(np.float32)
        v, f, t = _make_octa_tet_ellipsoid(ctr, rad, subdivisions=subdiv)
        f_ax = np.asarray(axis, dtype=np.float32) if axis is not None else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        al = float(np.linalg.norm(f_ax))
        if al > 1e-6:
            f_ax = f_ax / al
        bodies.append(EcorcheBody(
            name=name,
            kind=kind,
            verts=v,
            tris=f,
            tets=t if kind != "bone" else None,
            pad_id=pad_id,
            center=ctr,
            radii=rad,
            fiber_axis=f_ax,
        ))

    if extent <= 0.6:
        # --- HEAD / FACE ÉCORCHÉ ---
        # 1. Rigid Skull Bones (Cranium, Nasal Bone, L/R Zygomatic Arches, Mandible)
        y_mid = float(np.percentile(pts[:, 1], 55))
        _fit_body("cranium", "bone", pts[:, 1] >= y_mid, inset_frac=0.95, scale=0.88, subdiv=1)
        nb = getattr(atlas, "nasal_bone", None)
        if nb is not None and np.any(nb > 0.15):
            _fit_body("nasal_bone", "bone", nb > 0.15, inset_frac=0.80, scale=0.82, subdiv=1)

        x_mid = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
        if atlas.regions.ndim == 2 and atlas.regions.shape[1] == 3:
            cheek, jaw, chin = atlas.regions.T
            if np.any(cheek > 0.15):
                cy_mid = float(np.median(pts[cheek > 0.15, 1]))
                _fit_body("zygoma_l", "bone", (cheek > 0.15) & (pts[:, 1] >= cy_mid) & (pts[:, 0] < x_mid), inset_frac=0.90, scale=0.80)
                _fit_body("zygoma_r", "bone", (cheek > 0.15) & (pts[:, 1] >= cy_mid) & (pts[:, 0] >= x_mid), inset_frac=0.90, scale=0.80)
                # 2. Separate Watertight Malar/Cheek Fat Pads (L & R)
                _fit_body("malar_fat_l", "fat", (cheek > 0.15) & (pts[:, 0] < x_mid), pad_id=0, inset_frac=0.45, scale=0.85, subdiv=1)
                _fit_body("malar_fat_r", "fat", (cheek > 0.15) & (pts[:, 0] >= x_mid), pad_id=1, inset_frac=0.45, scale=0.85, subdiv=1)
            if np.any(jaw > 0.15):
                _fit_body("mandible", "bone", (jaw > 0.15) | (chin > 0.15), inset_frac=0.92, scale=0.84)
                _fit_body("buccal_jowl_fat_l", "fat", (jaw > 0.15) & (pts[:, 0] < x_mid), pad_id=2, inset_frac=0.45, scale=0.82, subdiv=1)
                _fit_body("buccal_jowl_fat_r", "fat", (jaw > 0.15) & (pts[:, 0] >= x_mid), pad_id=3, inset_frac=0.45, scale=0.82, subdiv=1)
                _fit_body("masseter_l", "muscle", (jaw > 0.25) & (pts[:, 0] < x_mid), pad_id=2, inset_frac=0.65, scale=0.75, subdiv=1)
                _fit_body("masseter_r", "muscle", (jaw > 0.25) & (pts[:, 0] >= x_mid), pad_id=3, inset_frac=0.65, scale=0.75, subdiv=1)
            if np.any(chin > 0.15):
                _fit_body("chin_fat", "fat", chin > 0.15, pad_id=4, inset_frac=0.45, scale=0.80, subdiv=1)
        if atlas.neck_fat is not None and np.any(atlas.neck_fat > 0.15):
            _fit_body("submental_fat", "fat", atlas.neck_fat > 0.15, pad_id=5, inset_frac=0.45, scale=0.78, subdiv=1)
    else:
        # --- BODY ÉCORCHÉ ---
        n_comp = atlas.compartments.shape[1] if atlas.compartments.ndim == 2 else 0
        for ci in range(n_comp):
            cw = atlas.compartments[:, ci]
            if np.any(cw > 0.15):
                ax = atlas.axes[ci] if (atlas.axes is not None and ci < len(atlas.axes)) else None
                _fit_body(f"muscle_{ci}", "muscle", cw > 0.15, pad_id=ci, inset_frac=0.60, scale=0.78, subdiv=1, axis=ax)
                _fit_body(f"fat_{ci}", "fat", cw > 0.15, pad_id=ci, inset_frac=0.35, scale=0.86, subdiv=1, axis=ax)

    return bodies


def _apply_rbf_landmark_warp(
    raw_meshes: list[tuple[str, np.ndarray, np.ndarray]],
    atlas,
    u_scale: float,
    src_anchor: np.ndarray,
    dst_anchor: np.ndarray,
):
    """Fit a regularized 3D Thin-Plate-Spline (RBF) warp from paired Z-Anatomy
    and MetaHuman FaceAtlas landmarks so skull, nasal bone, zygoma, mandible, and
    muscles conform smoothly to the target character's exact proportions.
    """
    dst_pts = np.asarray(atlas.rest, dtype=np.float32)
    dst_nrms = np.asarray(atlas.normals, dtype=np.float32)
    dst_depth = np.maximum(np.asarray(atlas.depth, dtype=np.float32), 0.004)
    dst_inner = dst_pts - dst_nrms * (0.85 * dst_depth)[:, None]
    x_mid_d = float(0.5 * (dst_pts[:, 0].min() + dst_pts[:, 0].max()))

    # Helper to find aligned Z-Anatomy mesh centroid matching any keyword (and optional side)
    def _src_landmark(keywords, side=0):
        pts_list = []
        for name, v, _f in raw_meshes:
            if any(k in name for k in keywords):
                va = (v - src_anchor[None, :]) * u_scale + dst_anchor[None, :]
                if side < 0:
                    va = va[va[:, 0] < x_mid_d]
                elif side > 0:
                    va = va[va[:, 0] >= x_mid_d]
                if len(va) > 0:
                    pts_list.append(va)
        if not pts_list:
            return None
        return np.vstack(pts_list).mean(axis=0).astype(np.float64)

    src_lm = []
    dst_lm = []

    def _pair(s_pt, d_mask):
        if s_pt is None or d_mask is None or int(np.sum(d_mask)) < 4:
            return
        d_pt = dst_inner[d_mask].mean(axis=0).astype(np.float64)
        src_lm.append(s_pt)
        dst_lm.append(d_pt)

    # 1. Cranium top
    _pair(_src_landmark(("parietal", "frontal")), dst_pts[:, 1] >= float(np.percentile(dst_pts[:, 1], 88)))
    # 2. Nasal bone
    nb = getattr(atlas, "nasal_bone", None)
    if nb is not None:
        _pair(_src_landmark(("nasal_bone", "nasal bone")), nb > 0.15)
    # 3. Nasal cartilage
    if atlas.cartilage is not None:
        front_cart = (atlas.cartilage > 0.15) & (np.abs(dst_pts[:, 0] - x_mid_d) < 0.04)
        _pair(_src_landmark(("nasal_septal", "nasal septal")), front_cart)
    # 4. L/R Zygomatic arch & Mandible/Chin
    if atlas.regions.ndim == 2 and atlas.regions.shape[1] == 3:
        cheek, jaw, chin = atlas.regions.T
        if np.any(cheek > 0.15):
            cy = float(np.median(dst_pts[cheek > 0.15, 1]))
            _pair(_src_landmark(("zygomatic",), side=-1), (cheek > 0.15) & (dst_pts[:, 1] >= cy) & (dst_pts[:, 0] < x_mid_d))
            _pair(_src_landmark(("zygomatic",), side=1), (cheek > 0.15) & (dst_pts[:, 1] >= cy) & (dst_pts[:, 0] >= x_mid_d))
        _pair(_src_landmark(("mandible",), side=-1), (jaw > 0.15) & (dst_pts[:, 0] < x_mid_d))
        _pair(_src_landmark(("mandible",), side=1), (jaw > 0.15) & (dst_pts[:, 0] >= x_mid_d))
        _pair(_src_landmark(("mandible",)), chin > 0.20)

    if len(src_lm) < 4:
        return None
    S = np.asarray(src_lm, dtype=np.float64)  # (K, 3)
    D = np.asarray(dst_lm, dtype=np.float64)  # (K, 3)
    K = len(S)
    diff = S[:, None, :] - S[None, :, :]
    R = np.linalg.norm(diff, axis=-1)
    # Regularized thin-plate-spline system: [R + lam*I, P; P^T, 0] [W; A] = [D - S; 0]
    lam = 0.015
    P = np.column_stack((np.ones(K), S))  # (K, 4)
    M = np.zeros((K + 4, K + 4), dtype=np.float64)
    M[:K, :K] = R + lam * np.eye(K)
    M[:K, K:] = P
    M[K:, :K] = P.T
    rhs = np.zeros((K + 4, 3), dtype=np.float64)
    rhs[:K] = D - S
    try:
        sol = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return None
    W = sol[:K]  # (K, 3)
    A = sol[K:]  # (4, 3)
    return S, W, A


def _constrain_registered_tissue(fitted, originals, atlas, scale, *, head=False):
    from anatomy_fit import constrain_soft_tissue, transfer_bone_contacts
    from anatomy_relax import relax_tissue
    import sys

    soft_indices = [i for i, item in enumerate(fitted) if item[3] in ("muscle", "fat")]
    if not soft_indices:
        return {}
    counts = [len(fitted[i][1]) for i in soft_indices]
    bone_pairs = [(originals[i], points, faces)
                  for i, (_, points, faces, kind) in enumerate(fitted) if kind == "bone"]
    source = np.concatenate([originals[i] for i in soft_indices])
    base = np.concatenate([fitted[i][1] for i in soft_indices])
    soft_points, attachments = transfer_bone_contacts(
        source, base, bone_pairs, scale,
        radius=.006 if head else .014,
    )
    # Keep the broad latissimus origin and humeral tendon on their dedicated
    # attachment field during contact relaxation. Other muscles keep their
    # original proximity-derived constraints.
    cursor = 0
    for i, count in zip(soft_indices, counts):
        if "latissimus" in fitted[i][0].lower():
            original = originals[i]
            lateral = np.abs(original[:, 0])
            height = original[:, 1]
            origin = (lateral <= np.percentile(lateral, 20)) | (height <= np.percentile(height, 18))
            insertion = (lateral >= np.percentile(lateral, 90)) & (height >= np.percentile(height, 65))
            anchors = np.flatnonzero(origin | insertion) + cursor
            soft_points[anchors] = base[anchors]
            attachments[anchors] = 1.0
        cursor += count
    if getattr(atlas, "triangles", None) is not None:
        soft_points, _ = relax_tissue(source, base, soft_points, attachments,
                                     [fitted[i][2] for i in soft_indices], counts, scale,
                                     np.asarray(atlas.rest, dtype=np.float32), atlas.triangles, head=head)
    else:
        soft_points, _ = constrain_soft_tissue(soft_points, np.asarray(atlas.rest, dtype=np.float32), None, scale, attachments)
    contact_weights = {}
    cursor = 0
    for i, count in zip(soft_indices, counts):
        name, _, faces, kind = fitted[i]
        contact_weights[name] = attachments[cursor:cursor+count].copy()
        fitted[i] = (name, soft_points[cursor:cursor+count], faces, kind)
        cursor += count
    print(f"Z-Anatomy fitted {len(fitted)} meshes; {np.count_nonzero(attachments > .1)} bone contacts.", file=sys.stderr)
    return contact_weights


def load_external_ecorche(
    path: str,
    atlas,
    *,
    offset=(0.0, 0.0, 0.0),
    scale_xyz=(1.0, 1.0, 1.0),
) -> list[EcorcheBody]:
    """Load external anatomy, registering recognized Z-Anatomy meshes to the rig.

    Other external anatomy assets retain the existing bounding-box placement.
    """
    if not path or not os.path.isfile(path):
        return []
    ext = os.path.splitext(path)[1].lower()
    raw_meshes: list[tuple[str, np.ndarray, np.ndarray]] = []

    if ext == ".blend":
        # Convert .blend on-the-fly via headless Blender into a temporary USDC (cleaned up immediately)
        import glob
        import shutil
        import subprocess
        import tempfile

        blender_exe = shutil.which("blender")
        if not blender_exe:
            cands = sorted(glob.glob(r"C:\Program Files\Blender Foundation\*\blender.exe"), reverse=True)
            if cands:
                blender_exe = cands[0]
        if not blender_exe:
            return []
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_usd = os.path.join(tmpdir, "ecorche_tmp.usdc")
            tmp_py = os.path.join(tmpdir, "export_tmp.py")
            with open(tmp_py, "w", encoding="utf-8") as fh:
                fh.write(
                    "import bpy\n"
                    f"bpy.ops.wm.usd_export(filepath={tmp_usd!r}, export_materials=False)\n"
                )
            res = subprocess.run(
                [blender_exe, "--background", path, "--python", tmp_py],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            if res.returncode != 0 or not os.path.isfile(tmp_usd):
                return []
            return load_external_ecorche(tmp_usd, atlas, offset=offset, scale_xyz=scale_xyz)

    if ext in (".usd", ".usda", ".usdc"):
        from pxr import Usd, UsdGeom
        stage = Usd.Stage.Open(path)
        if not stage:
            return []
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        is_z_up = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
        meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            m = UsdGeom.Mesh(prim)
            p_attr = m.GetPointsAttr().Get()
            fvi = m.GetFaceVertexIndicesAttr().Get()
            fvc = m.GetFaceVertexCountsAttr().Get()
            if not p_attr or not fvi or not fvc:
                continue
            pts_local = np.asarray(p_attr, dtype=np.float64)
            xf = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            pts_m = ((pts_local @ xf[:3, :3] + xf[3, :3]) * meters_per_unit).astype(np.float32)
            if is_z_up:
                # Convert Z-up (Blender export) to Y-up (MetaHuman)
                pts_m = np.column_stack((pts_m[:, 0], pts_m[:, 2], -pts_m[:, 1])).astype(np.float32)
            # Triangulate polygons
            tris_list = []
            off = 0
            for cnt in fvc:
                c = int(cnt)
                for k in range(1, c - 1):
                    tris_list.append((int(fvi[off]), int(fvi[off + k]), int(fvi[off + k + 1])))
                off += c
            if tris_list:
                # Use parent Xform name when Blender names mesh data "Mesh"
                pname = prim.GetParent().GetName().lower() if prim.GetParent() else ""
                mname = prim.GetName().lower()
                label = f"{pname}_{mname}" if pname and pname != mname else mname
                # Skip floating 3D text title meshes in Z-Anatomy (e.g. "Skeletal system.g.001")
                if any(skip in label for skip in ("system", "label", "text", "arrow", "pin_")):
                    continue
                faces = np.asarray(tris_list, dtype=np.int32)
                if (m.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (np.linalg.det(xf[:3, :3]) < 0):
                    # A reflected transform reverses the authored orientation.
                    faces = faces[:, [0, 2, 1]]
                raw_meshes.append((label, pts_m, faces))
    elif ext == ".obj":
        cur_name = "ecorche"
        verts_all = []
        faces_by_name: dict[str, list[tuple[int, int, int]]] = {}
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith(("o ", "g ")):
                    cur_name = s.split(None, 1)[1].strip().lower()
                elif s.startswith("v "):
                    parts = s.split()
                    if len(parts) >= 4:
                        verts_all.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif s.startswith("f "):
                    parts = s.split()[1:]
                    idx = [int(p.split("/")[0]) - 1 for p in parts if p]
                    fl = faces_by_name.setdefault(cur_name, [])
                    for k in range(1, len(idx) - 1):
                        fl.append((idx[0], idx[k], idx[k + 1]))
        if verts_all:
            v_arr = np.asarray(verts_all, dtype=np.float32)
            for name, fl in faces_by_name.items():
                if fl:
                    raw_meshes.append((name, v_arr, np.asarray(fl, dtype=np.int32)))

    if not raw_meshes:
        return []

    from anatomy_fit import AnatomyFit, TorsoEnvelope, FootEnvelope, _is_trunk_structure, anatomical_name, is_foot_bone, z_anatomy_kind

    source_names = {anatomical_name(name) for name, _, _ in raw_meshes}
    z_anatomy = {"humerus_l", "humerus_r", "femur_l", "femur_r", "vertebra_t1"}.issubset(source_names)
    z_head = {"parietal_bone_l", "parietal_bone_r", "mandible", "zygomatic_bone_l"}.issubset(source_names)
    target = np.asarray(atlas.rest, dtype=np.float32)
    dst_min, dst_max = target.min(axis=0), target.max(axis=0)
    dst_ext = np.maximum(dst_max - dst_min, 1e-4)
    is_body = getattr(atlas, "is_body", False)
    is_head = float(dst_ext.max()) <= 0.6
    if z_head and is_body and not z_anatomy:
        raise ValueError("Select the full Z-Anatomy asset for fitting the MetaHuman body.")
    if z_head and not is_body and (not is_head or dst_ext.max() < .12 or not np.any(atlas.regions[:, 1:] > .05)):
        raise ValueError("Select the complete MetaHuman head skin to fit the Z-Anatomy head.")
    fitted = None
    contact_weights = {}
    if z_anatomy and is_body:
        registration = AnatomyFit(raw_meshes, atlas.joint_frames or {})
        required = np.stack([registration.target[joint] for joint in (
            "pelvis", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "foot_l", "foot_r",
        )])
        margin = .035 * registration.scale
        if np.any(required < dst_min - margin) or np.any(required > dst_max + margin):
            raise ValueError("Select the complete MetaHuman body skin to fit full Z-Anatomy.")
        height = target @ registration.target_up
        low, high = height.min(), height.max()
        torso = TorsoEnvelope(registration, raw_meshes, target, getattr(atlas, "triangles", None))
        feet = {side: FootEnvelope(registration, side, raw_meshes, target) for side in ("l", "r")
                if f"ball_{side}" in registration.source and f"ball_{side}" in registration.target}
        head_reg = None
        head_sub = getattr(atlas, "head_sub_atlas", None)
        if head_sub is not None:
            try:
                from anatomy_head_fit import HeadAnatomyFit
                # Anchor the base of the cervical spine (C7) directly onto the
                # fitted thoracic envelope so C7 meets T1 seamlessly with zero gap.
                neck_base = None
                src_c7 = next((v for nm, v, _ in raw_meshes if anatomical_name(nm) == "vertebra_c7"), None)
                if src_c7 is not None and len(src_c7):
                    c7_pt = src_c7.mean(axis=0) + np.array([0.0, 0.0, 0.012], dtype=np.float64)
                    neck_base = torso.deform(c7_pt[None, :])[0]
                head_reg = HeadAnatomyFit(raw_meshes, head_sub, neck_base=neck_base)
            except Exception as exc:
                import sys
                print(f"Whole-human craniofacial head fit unavailable ({exc}); using body lattice for head.", file=sys.stderr)
        y_neck_lo = float(registration.source.get("neck_01", np.array([0.0, 1.38, 0.0]))[1])
        y_neck_hi = float(registration.source.get("head", registration.source.get("neck_02", np.array([0.0, 1.50, 0.0])))[1])
        if y_neck_hi <= y_neck_lo + 0.03:
            y_neck_hi = y_neck_lo + 0.10
        fitted = []
        originals = []
        for name, vertices, faces in raw_meshes:
            kind = z_anatomy_kind(name)
            if kind is None:
                continue
            source_name = anatomical_name(name)
            side = source_name[-1] if source_name.endswith(("_l", "_r")) else ""
            is_body_only_bone = (
                source_name.startswith(("humerus", "radius", "ulna", "femur", "tibia", "fibula", "vertebra_t", "vertebra_l", "scapula", "clavicle", "hip_bone", "sacrum"))
                or any(part in source_name for part in ("_rib", "sternum", "intercostal", "thoracis", "pectoralis", "deltoid", "latissimus", "lumborum"))
            )
            is_craniofacial_rigid = (
                kind in ("bone", "cartilage")
                and (
                    source_name in ("mandible", "vomer", "frontal_bone", "occipital_bone", "sphenoid_bone", "ethmoid_bone", "nasal_septal_cartilage")
                    or source_name.startswith((
                        "maxilla", "parietal_bone", "temporal_bone", "zygomatic_bone",
                        "nasal_bone", "lacrimal_bone", "palatine_bone", "inferior_nasal_concha",
                        "lateral_process_of_nasal_septal_cartilage", "major_alar_cartilage",
                        "minor_alar_cartilage", "upper_", "lower_",
                    ))
                )
            )
            src_y_min = float(vertices[:, 1].min())
            src_y_max = float(vertices[:, 1].max())
            src_y_mid = float(vertices[:, 1].mean())
            if head_reg is not None and not is_body_only_bone and (is_craniofacial_rigid or src_y_min >= y_neck_hi - 0.035):
                # Pure craniofacial bone, nasal cartilage, or facial muscle: use eye/mouth/jaw-exact HeadAnatomyFit directly
                points = head_reg.deform(name, vertices, kind)
            else:
                if _is_trunk_structure(name):
                    points = torso.deform(vertices)
                elif kind == "bone" and source_name.startswith("scapula_"):
                    points = torso.fit_scapula(name, vertices)
                elif kind == "bone" and source_name.startswith("clavicle_"):
                    points = torso.fit_clavicle(name, vertices)
                elif kind == "bone" and is_foot_bone(name) and side in feet:
                    points = feet[side].deform(vertices)
                elif kind == "bone":
                    points = registration.fit_bone(name, vertices)
                elif kind == "muscle" and "latissimus" in source_name:
                    points = torso.fit_latissimus(name, vertices, faces)
                elif kind == "muscle" and "trapezius" in source_name:
                    points = torso.fit_trapezius(name, vertices, head_reg=head_reg)
                elif kind == "muscle" and "gluteus" in source_name:
                    points = torso.fit_gluteus(name, vertices)
                elif kind == "muscle" and any(
                    nk in source_name for nk in (
                        "sternocleidomastoid", "platysma", "omohyoid", "sternohyoid",
                        "sternothyroid", "thyrohyoid", "scalene", "longus_colli",
                        "longus_capitis", "splenius", "levator_scapulae", "semispinalis_capitis",
                    )
                ):
                    # Route bilateral cervical/neck muscles symmetrically via torso + head_reg
                    # instead of the asymmetric Delaunay body lattice (fixes L/R SCM offset).
                    points = torso.deform(vertices)
                else:
                    points = torso.blend(vertices, registration.fit_muscle(name, vertices))
                    if side in feet:
                        fraction = np.clip((registration.source[f"foot_{side}"][1] + .025 - vertices[:, 1]) / .05, 0., 1.)
                        active = fraction > 0.
                        if active.any():
                            points[active] += (feet[side].deform(vertices[active]) - points[active]) * fraction[active, None]
                # Smoothly blend neck-spanning muscles/vertebrae (SCM, platysma, C-spine)
                # between body registration at C7 and exact craniofacial fit at C1/skull base.
                # (trapezius already incorporates head_reg directly inside fit_trapezius.)
                if head_reg is not None and not is_body_only_bone and "trapezius" not in source_name and src_y_max > y_neck_lo - 0.01:
                    h_pts = head_reg.deform(name, vertices, kind)
                    if kind == "bone" and src_y_mid >= y_neck_hi - 0.02:
                        points = h_pts
                    else:
                        t_n = np.clip((vertices[:, 1] - y_neck_lo) / (y_neck_hi - y_neck_lo), 0.0, 1.0)
                        w_h = (t_n * t_n * (3.0 - 2.0 * t_n)).astype(np.float32)[:, None]
                        points = ((1.0 - w_h) * points + w_h * h_pts).astype(np.float32)
            # Body and head are separate MetaHuman skins. Scope the anatomy to
            # this skin while retaining complete anatomical mesh topology.
            center_height = points.mean(axis=0) @ registration.target_up
            if center_height < low - .025 * registration.scale or center_height > high + .025 * registration.scale:
                continue
            fitted.append((name, points, faces, kind))
            originals.append(vertices)
        contact_weights = _constrain_registered_tissue(fitted, originals, atlas, registration.scale)
        dst_anchor = registration.target["pelvis"]
    elif z_head and is_head:
        from anatomy_head_fit import HeadAnatomyFit
        try:
            registration = HeadAnatomyFit(raw_meshes, atlas)
        except ValueError as exc:
            import sys
            print(f"Z-Anatomy head landmark registration unavailable: {exc} Using cranial bounds fit.", file=sys.stderr)
        else:
            height = target @ registration.target_up
            low, high = height.min(), height.max()
            cutoff = registration.source_jaw[1] - .26
            fitted, originals = [], []
            for name, vertices, faces in raw_meshes:
                kind = z_anatomy_kind(name)
                if kind is None or vertices[:, 1].min() < cutoff:
                    continue
                source_name = anatomical_name(name)
                if source_name.startswith(("humerus", "radius", "ulna", "femur", "tibia", "fibula", "vertebra_t", "scapula", "clavicle")) or any(part in source_name for part in ("_rib", "sternum", "intercostal", "thoracis", "pectoralis", "deltoid", "latissimus", "lumborum")):
                    continue
                points = registration.deform(name, vertices, kind)
                fitted_height = points.mean(0) @ registration.target_up
                if not low - .018 <= fitted_height <= high + .015:
                    continue
                fitted.append((name, points, faces, kind))
                originals.append(vertices)
            contact_weights = _constrain_registered_tissue(fitted, originals, atlas, registration.scale, head=True)
            dst_anchor = registration.target_eye

    # Auto-fit external écorché to target MetaHuman using UNIFORM scale (never
    # warps or shears skull proportions). On head meshes, measure strictly from
    # cranial/facial bone meshes (ignoring ribs/clavicles at the bottom).
    dst_pts = target

    if fitted is None and is_head:
        skull_keys = ("parietal", "frontal", "occipital", "temporal", "mandible", "maxilla", "zygomatic", "nasal")
        skull_pts_list = [m[1] for m in raw_meshes if any(k in m[0] for k in skull_keys)
                          and (not z_head or z_anatomy_kind(m[0]) == "bone")]
        ref_src = np.vstack(skull_pts_list or [m[1] for m in raw_meshes])
        s_min, s_max = ref_src.min(axis=0), ref_src.max(axis=0)
        s_h = max(float(s_max[1] - s_min[1]), 1e-4)
        # Measure MetaHuman head height from top of scalp to bottom of chin/jaw
        chin_y = float(dst_min[1])
        if atlas.regions.ndim == 2 and atlas.regions.shape[1] == 3 and np.any(atlas.regions[:, 2] > 0.2):
            chin_y = float(dst_pts[atlas.regions[:, 2] > 0.2, 1].min())
        elif atlas.regions.ndim == 2 and atlas.regions.shape[1] == 3 and np.any(atlas.regions[:, 1] > 0.2):
            chin_y = float(dst_pts[atlas.regions[:, 1] > 0.2, 1].min())
        d_h = max(float(dst_max[1] - chin_y), 0.14)
        u_scale = (d_h / s_h) * 0.94
        src_anchor = np.array([
            float(0.5 * (s_min[0] + s_max[0])),
            float(s_max[1]),
            float(0.5 * (s_min[2] + s_max[2])),
        ], dtype=np.float32)
        # Estimate head Z-center from upper head vertices (above chin, excluding shoulders)
        head_only = dst_pts[dst_pts[:, 1] >= chin_y]
        hz_mid = float(0.5 * (head_only[:, 2].min() + head_only[:, 2].max())) if len(head_only) > 0 else float(0.5 * (dst_min[2] + dst_max[2]))
        dst_anchor = np.array([
            float(0.5 * (dst_min[0] + dst_max[0])),
            float(dst_max[1] - 0.005),
            hz_mid,
        ], dtype=np.float32)
        if z_head:
            # Full Z-Anatomy can also be selected on a separate MetaHuman head.
            # Use the cranial fit and bounded skin-landmark refinement locally.
            warp = _apply_rbf_landmark_warp(raw_meshes, atlas, u_scale, src_anchor, dst_anchor)
            fitted = []
            originals = []
            for name, vertices, faces in raw_meshes:
                kind = z_anatomy_kind(name)
                if kind is None:
                    continue
                points = ((vertices - src_anchor) * u_scale + dst_anchor).astype(np.float32)
                if not dst_min[1] - .025 <= points[:, 1].mean() <= dst_max[1] + .015:
                    continue
                if warp is not None and kind != "bone":
                    landmarks, weights, affine = warp
                    distances = np.linalg.norm(points[:, None, :] - landmarks[None, :, :], axis=2)
                    displacement = distances @ weights + np.column_stack((np.ones(len(points)), points)) @ affine
                    magnitude = np.linalg.norm(displacement, axis=1)
                    limit = max(d_h * .065, 1e-5)
                    points = (points + displacement * np.minimum(1., limit / np.maximum(magnitude, 1e-8))[:, None]).astype(np.float32)
                fitted.append((name, points, faces, kind))
                originals.append(vertices)
            contact_weights = _constrain_registered_tissue(fitted, originals, atlas, u_scale, head=True)
    elif fitted is None:
        all_src = np.vstack([m[1] for m in raw_meshes])
        s_min, s_max = all_src.min(axis=0), all_src.max(axis=0)
        u_scale = float(dst_ext[1] / max(float(s_max[1] - s_min[1]), 1e-4)) * 0.94
        src_anchor = np.array([
            float(np.median(all_src[:, 0])),
            float(s_max[1]),
            float(0.5 * (s_min[2] + s_max[2])),
        ], dtype=np.float32)
        dst_anchor = np.array([
            float(0.5 * (dst_min[0] + dst_max[0])),
            float(dst_max[1] - 0.01),
            float(0.5 * (dst_min[2] + dst_max[2])),
        ], dtype=np.float32)

    off_v = np.asarray(offset if offset is not None else (0.0, 0.0, 0.0), dtype=np.float32)
    scl_v = np.asarray(scale_xyz if scale_xyz is not None else (1.0, 1.0, 1.0), dtype=np.float32)

    bodies: list[EcorcheBody] = []
    pad_counter = 0
    input_meshes = fitted if fitted is not None else [(name, v, f, None) for name, v, f in raw_meshes]
    for name, v, f, fitted_kind in input_meshes:
        vf = v if fitted_kind is not None else ((v - src_anchor[None, :]) * u_scale + dst_anchor[None, :]).astype(np.float32)
        # Apply user manual fine-tune scale (around dst_anchor) and offset
        vf = ((vf - dst_anchor[None, :]) * scl_v[None, :] + dst_anchor[None, :] + off_v[None, :]).astype(np.float32)
        if fitted_kind is not None:
            kind = fitted_kind
            pid = -1 if kind in ("bone", "cartilage") else pad_counter
            if pid >= 0:
                pad_counter += 1
        elif any(k in name for k in ("skull", "bone", "mandible", "cranium", "maxilla", "zygoma", "nasal", "rib", "spine", "pelvis", "clavicle")):
            kind = "bone"
            pid = -1
        elif any(k in name for k in ("fat", "pad", "buccal", "malar", "submental", "adipose")):
            kind = "fat"
            pid = pad_counter
            pad_counter += 1
        elif any(k in name for k in ("cartilage", "septum", "ear")):
            kind = "cartilage"
            pid = -1
        else:
            kind = "muscle"
            pid = pad_counter
            pad_counter += 1
        ctr = vf.mean(axis=0).astype(np.float32)
        rad = np.maximum(np.percentile(np.abs(vf - ctr[None, :]), 85, axis=0), 0.005).astype(np.float32)
        # Compute principal fiber axis (origin-to-insertion) via PCA for muscle bodies
        rel = (vf - ctr[None, :]).astype(np.float64)
        cov = rel.T @ rel
        evals, evecs = np.linalg.eigh(cov)
        f_ax = evecs[:, -1].astype(np.float32)
        al = float(np.linalg.norm(f_ax))
        f_ax = (f_ax / al) if al > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        along = (vf - ctr[None, :]) @ f_ax
        half_len = max(float(np.percentile(np.abs(along), 92)), 0.008)
        bodies.append(EcorcheBody(
            name=name,
            kind=kind,
            verts=vf,
            tris=f,
            tets=None,
            pad_id=pid,
            center=ctr,
            radii=rad,
            fiber_axis=f_ax,
            rest_verts=vf.copy(),
            half_len=half_len,
            muscle_scale=1.0,
            is_external=True,
            is_registered=fitted_kind is not None,
            attachment_weights=contact_weights.get(name),
        ))
    return bodies


def compute_skin_to_ecorche_fat_depth(
    skin_rest: np.ndarray,
    bodies: list[EcorcheBody],
    *,
    max_depth: float = 0.035,
    skin_normals: np.ndarray | None = None,
    signed: bool = False,
) -> np.ndarray | None:
    """Estimate subcutaneous fat thickness at every skin vertex as the distance
    from the outer skin to the nearest imported bone, cartilage, or muscle surface.
    """
    inner_bodies = [b for b in bodies if b.kind in ("bone", "cartilage", "muscle") and len(b.verts) > 0]
    if inner_bodies and all(getattr(b, "is_registered", False) for b in inner_bodies):
        from anatomy_fit import tissue_surface_distance, signed_inward_tissue_clearance
        if skin_normals is not None:
            depth = signed_inward_tissue_clearance(skin_rest, skin_normals, inner_bodies, max_depth)
            if depth is not None:
                return np.clip(depth, -float(max_depth) if signed else 0.0, float(max_depth)).astype(np.float32)
        distance = tissue_surface_distance(np.asarray(skin_rest, dtype=np.float32), inner_bodies, max_depth)
        if distance is not None:
            return np.clip(distance, .002, float(max_depth)).astype(np.float32)
    inner_list = [b.verts for b in inner_bodies]
    if not inner_list:
        return None
    inner_pts = np.vstack(inner_list).astype(np.float32)
    # Stride-sample up to ~4000 inner bone/muscle surface points for fast <30ms evaluation
    stride = max(1, len(inner_pts) // 4000)
    sample = inner_pts[::stride]
    pts = np.asarray(skin_rest, dtype=np.float32)
    n_skin = len(pts)
    min_d = np.empty(n_skin, dtype=np.float32)
    chunk = 512
    for s in range(0, n_skin, chunk):
        e = min(s + chunk, n_skin)
        diff = pts[s:e, None, :] - sample[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        min_d[s:e] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return np.clip(min_d, 0.002, float(max_depth)).astype(np.float32)
