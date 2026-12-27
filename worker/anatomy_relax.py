"""Topology-aware relaxation of fitted muscle surfaces and template contacts."""
from __future__ import annotations

import sys
import numpy as np

from anatomy_fit import _warp_runtime
from deformation_guard import GeometryAcceptanceGuard


def close_skin_seam(points, triangles):
    """Cap the large shared MetaHuman head/body seam for containment queries.

    This creates temporary collision triangles only, preserving the original
    mesh and any other small openings. A coherent oriented boundary is required.
    """
    triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    boundary = edges[first[counts == 1]]
    if not len(boundary):
        return points, triangles
    outgoing = {}
    incoming = {}
    for a, b in boundary:
        outgoing.setdefault(int(a), []).append(int(b))
        incoming.setdefault(int(b), []).append(int(a))
    loops = []
    visited = set()
    for start in outgoing:
        if start in visited:
            continue
        current = start
        loop = []
        while current not in visited and len(outgoing.get(current, [])) == len(incoming.get(current, [])) == 1:
            visited.add(current)
            loop.append(current)
            current = outgoing[current][0]
        if current == start and len(loop) >= 3:
            loops.append(np.asarray(loop, dtype=np.int32))
    if not loops:
        return points, triangles
    seam = max(loops, key=lambda loop: np.linalg.norm(points[loop] - points[np.roll(loop, 1)], axis=1).sum())
    # The MetaHuman body/head seam is much larger than facial openings.
    if len(seam) < 12 or np.ptp(points[seam], axis=0).max() < .10:
        return points, triangles
    center = points[seam].mean(axis=0, keepdims=True)
    cap = np.column_stack((np.roll(seam, -1), seam, np.full(len(seam), len(points), dtype=np.int32)))
    return np.concatenate((points, center)), np.concatenate((triangles, cap))


def _scope_seam(points, counts, skin, skin_faces, scale):
    """Compress complete crossing muscles to the selected skin's seam extent.

    A smooth axial map preserves mesh connectivity and avoids the long spikes
    produced by independently projecting far-away tendon vertices to the cap.
    """
    capped, faces = close_skin_seam(skin, skin_faces)
    if len(capped) == len(skin):
        return points
    cap_faces = faces[len(np.asarray(skin_faces).reshape(-1, 3)):]
    boundary = np.unique(cap_faces[:, :2])
    center = capped[-1]
    _, _, vh = np.linalg.svd(skin[boundary] - center, full_matrices=False)
    axis = vh[-1]
    if np.dot(skin.mean(0) - center, axis) < 0.:
        axis = -axis
    minimum = float(np.min((skin - center) @ axis)) + .002 * scale
    transition = minimum + .042 * scale
    result = points.copy()
    cursor = 0
    for count in counts:
        mesh_points = result[cursor:cursor+count]
        axial = (mesh_points - center) @ axis
        old_minimum = float(axial.min())
        if old_minimum < minimum:
            ratio = (transition - minimum) / (transition - old_minimum)
            active = axial < transition
            shifted = minimum + (axial[active] - old_minimum) * ratio
            mesh_points[active] += (shifted - axial[active])[:, None] * axis
        cursor += count
    return result


class TissueRelaxation:
    def __init__(self, source, base, bone_fit, attachments, faces, counts, scale, skin, skin_faces, head):
        self.wp = wp = _warp_runtime()
        if wp is None:
            raise RuntimeError("Warp is required for topology-aware anatomy relaxation")
        wp.init()
        self.device = "cuda:0" if wp.is_cuda_available() else "cpu"
        self.scale = float(scale)
        self.head = head
        self.count = len(base)
        self.faces = faces
        self.counts = counts
        self.source = np.asarray(source, dtype=np.float32)
        self.base = np.asarray(base, dtype=np.float32)
        self.attachments = wp.array(attachments, dtype=float, device=self.device)
        self.points = wp.array(base, dtype=wp.vec3, device=self.device)
        self.accum = wp.zeros(self.count, dtype=wp.vec3, device=self.device)
        self.degree = wp.array(np.bincount(np.concatenate(faces).ravel(), minlength=self.count).astype(np.float32) * 2., dtype=float, device=self.device)
        self.triangles = wp.array(np.concatenate(faces), dtype=wp.vec3i, device=self.device)
        skin, skin_faces = close_skin_seam(skin, skin_faces)
        self.skin_mesh = wp.Mesh(points=wp.array(skin, dtype=wp.vec3, device=self.device), indices=wp.array(np.asarray(skin_faces, dtype=np.int32).ravel(), dtype=wp.int32, device=self.device))
        self._build_kernels(wp)
        data = wp.array(bone_fit - base, dtype=wp.vec3, device=self.device)
        weights = wp.array(.20 + 9. * attachments ** 2, dtype=float, device=self.device)
        self._apply(self._smooth(data, weights, 6, 1.7))

    def _build_kernels(self, wp):
        @wp.kernel
        def accumulate(triangles: wp.array(dtype=wp.vec3i), delta: wp.array(dtype=wp.vec3), total: wp.array(dtype=wp.vec3)):
            tri = triangles[wp.tid()]
            a, b, c = tri[0], tri[1], tri[2]
            wp.atomic_add(total, a, delta[b] + delta[c])
            wp.atomic_add(total, b, delta[a] + delta[c])
            wp.atomic_add(total, c, delta[a] + delta[b])

        @wp.kernel
        def update(desired: wp.array(dtype=wp.vec3), total: wp.array(dtype=wp.vec3),
                   degree: wp.array(dtype=float), data_weight: wp.array(dtype=float),
                   regularization: float, out: wp.array(dtype=wp.vec3)):
            i = wp.tid()
            average = total[i] / wp.max(degree[i], 1.)
            w = data_weight[i]
            out[i] = (desired[i] * w + average * regularization) / (w + regularization)

        @wp.kernel
        def add_delta(points: wp.array(dtype=wp.vec3), correction: wp.array(dtype=wp.vec3), fraction: float):
            i = wp.tid()
            points[i] = points[i] + correction[i] * fraction

        @wp.kernel
        def skin_correction(mesh: wp.uint64, margin: float, search: float, max_step: float,
                            points: wp.array(dtype=wp.vec3), attachments: wp.array(dtype=float),
                            data: wp.array(dtype=wp.vec3), weights: wp.array(dtype=float), outside: wp.array(dtype=float)):
            i = wp.tid()
            p = points[i]
            data[i] = wp.vec3(0.)
            weights[i] = .25
            outside[i] = 0.
            hit = wp.mesh_query_point_sign_normal(mesh, p, search)
            if hit.result:
                q = wp.mesh_eval_position(mesh, hit.face, hit.u, hit.v)
                n = wp.mesh_eval_face_normal(mesh, hit.face)
                signed = wp.length(p - q) * hit.sign
                outside[i] = wp.max(signed, 0.)
                if signed > -margin:
                    correction = q - n * margin - p
                    length = wp.length(correction)
                    if length > 1.e-8:
                        # Retain strong bone contacts where possible while still
                        # moving exposed superficial tissue beneath the skin.
                        mobility = 1. - .65 * attachments[i]
                        data[i] = correction * wp.min(1., max_step / length) * mobility
                        weights[i] = 5.5

        @wp.kernel
        def muscle_correction(source_ids: wp.array(dtype=wp.uint64), target_ids: wp.array(dtype=wp.uint64),
                              offsets: wp.array(dtype=int), neighbors: wp.array(dtype=int), owner: wp.array(dtype=int),
                              source: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3), attachments: wp.array(dtype=float),
                              scale: float, search: float, correction: wp.array(dtype=wp.vec3),
                              weights: wp.array(dtype=float), excess: wp.array(dtype=float)):
            i = wp.tid()
            body = owner[i]
            p = points[i]
            best = float(0.)
            push = wp.vec3(0.)
            for j in range(offsets[body], offsets[body + 1]):
                other = neighbors[j]
                hit = wp.mesh_query_point_sign_normal(target_ids[other], p, search)
                if hit.result and hit.sign < 0.:
                    q = wp.mesh_eval_position(target_ids[other], hit.face, hit.u, hit.v)
                    depth = wp.length(p - q)
                    if depth > .0015 * scale:
                        old_hit = wp.mesh_query_point_sign_normal(source_ids[other], source[i], .025)
                        allowed = .0015 * scale
                        if old_hit.result and old_hit.sign < 0.:
                            old_q = wp.mesh_eval_position(source_ids[other], old_hit.face, old_hit.u, old_hit.v)
                            allowed = allowed + wp.length(source[i] - old_q) * scale
                        amount = depth - allowed
                        if amount > best:
                            best = amount
                            # The closest-point direction moves an interior
                            # point out even along a shared edge of an open mesh.
                            n = wp.normalize(q - p)
                            push = n * wp.min(amount * .45, .004 * scale)
            excess[i] = best
            correction[i] = push * (1. - .80 * attachments[i])
            weights[i] = wp.where(best > 0., 4., .35)

        self.accumulate = accumulate
        self.update = update
        self.add_delta = add_delta
        self.skin_correction = skin_correction
        self.muscle_correction = muscle_correction

    def _smooth(self, desired, weights, passes, strength):
        wp = self.wp
        current = wp.clone(desired)
        out = wp.empty_like(desired)
        for _ in range(passes):
            self.accum.zero_()
            wp.launch(self.accumulate, dim=len(self.triangles), inputs=[self.triangles, current, self.accum], device=self.device)
            wp.launch(self.update, dim=self.count, inputs=[desired, self.accum, self.degree, weights, strength, out], device=self.device)
            current, out = out, current
        return current

    def _apply(self, correction, fraction=1.):
        self.wp.launch(self.add_delta, dim=self.count, inputs=[self.points, correction, float(fraction)], device=self.device)

    def fit_skin(self, iterations=4):
        wp = self.wp
        correction = wp.zeros(self.count, dtype=wp.vec3, device=self.device)
        weights = wp.zeros(self.count, dtype=float, device=self.device)
        outside = wp.zeros(self.count, dtype=float, device=self.device)
        margin = (.0015 if self.head else .003) * self.scale
        search = (.07 if self.head else .16) * self.scale
        for _ in range(iterations):
            wp.launch(self.skin_correction, dim=self.count, inputs=[self.skin_mesh.id, margin, search, .018 * self.scale,
                      self.points, self.attachments, correction, weights, outside], device=self.device)
            self._apply(self._smooth(correction, weights, 5, 2.2))
        # Measure the resulting clearance without doing another destructive snap.
        wp.launch(self.skin_correction, dim=self.count, inputs=[self.skin_mesh.id, margin, search, .018 * self.scale,
                  self.points, self.attachments, correction, weights, outside], device=self.device)
        return int(np.count_nonzero(outside.numpy() > .002 * self.scale))

    def relax_muscle_contacts(self, iterations=4):
        """Reduce newly introduced inter-muscle overlap with Jacobi contact steps."""
        wp = self.wp
        if not wp.is_cuda_available() or len(self.counts) < 2:
            return None
        points = self.points.numpy()
        starts = np.concatenate(([0], np.cumsum(self.counts))).astype(np.int32)
        bounds = np.array([(points[a:b].min(0), points[a:b].max(0)) for a, b in zip(starts, starts[1:])])
        padding = .018 * self.scale
        intersects = np.all((bounds[:, 0, None, :] - padding <= bounds[None, :, 1, :]) &
                            (bounds[:, 1, None, :] + padding >= bounds[None, :, 0, :]), axis=2)
        np.fill_diagonal(intersects, False)
        neighbors = np.nonzero(intersects)[1].astype(np.int32)
        offsets = np.concatenate(([0], np.cumsum(intersects.sum(axis=1)))).astype(np.int32)
        source_points = wp.array(self.source, dtype=wp.vec3, device=self.device)
        source_meshes, target_meshes = [], []
        for start, end, faces in zip(starts, starts[1:], self.faces):
            triangles = wp.array((faces - start).ravel(), dtype=wp.int32, device=self.device)
            source_meshes.append(wp.Mesh(points=source_points[int(start):int(end)], indices=triangles))
            target_meshes.append(wp.Mesh(points=self.points[int(start):int(end)], indices=triangles))
        source_ids = wp.array([mesh.id for mesh in source_meshes], dtype=wp.uint64, device=self.device)
        target_ids = wp.array([mesh.id for mesh in target_meshes], dtype=wp.uint64, device=self.device)
        neighbors = wp.array(neighbors, dtype=int, device=self.device)
        offsets = wp.array(offsets, dtype=int, device=self.device)
        owner = wp.array(np.repeat(np.arange(len(self.counts), dtype=np.int32), self.counts), dtype=int, device=self.device)
        correction = wp.zeros(self.count, dtype=wp.vec3, device=self.device)
        weights = wp.zeros(self.count, dtype=float, device=self.device)
        excess = wp.zeros(self.count, dtype=float, device=self.device)
        def measure():
            wp.launch(self.muscle_correction, dim=self.count, inputs=[source_ids, target_ids, offsets, neighbors, owner,
                      source_points, self.points, self.attachments, self.scale, padding, correction, weights, excess], device=self.device)
            values = excess.numpy()
            return (int(np.count_nonzero(values > .002 * self.scale)), float(np.dot(values, values)))

        def refit():
            for mesh in target_meshes:
                mesh.refit()

        before = current = measure()
        skin_exposed = self.fit_skin(0)
        for _ in range(iterations):
            proposal = self._smooth(correction, weights, 3, 1.5)
            saved = wp.clone(self.points)
            for fraction in (1., .5, .25, .125):
                wp.copy(self.points, saved)
                self._apply(proposal, fraction)
                candidate_skin = self.fit_skin(1)
                refit()
                candidate = measure()
                # A simultaneous contact move may introduce contact elsewhere.
                # Only retain steps that lower the measured penetration energy.
                if candidate[1] < current[1] * .999 and candidate_skin <= skin_exposed + 2:
                    current = candidate
                    skin_exposed = candidate_skin
                    break
            else:
                wp.copy(self.points, saved)
                refit()
                break
        return before, current


def relax_tissue(source, base, bone_fit, attachments, local_faces, counts, scale, skin, skin_faces, *, head=False):
    """Constrain the surfaces while preserving their individual topology."""
    faces = []
    cursor = 0
    for local, count in zip(local_faces, counts):
        faces.append(np.asarray(local, dtype=np.int32) + cursor)
        cursor += count
    if not faces or skin_faces is None or not len(skin_faces) or _warp_runtime() is None:
        return bone_fit, None
    base = _scope_seam(base, counts, skin, skin_faces, scale)
    bone_fit = _scope_seam(bone_fit, counts, skin, skin_faces, scale)
    relax = TissueRelaxation(source, base, bone_fit, attachments, faces, counts, scale, skin, skin_faces, head)
    before_skin = relax.fit_skin(6)
    contacts = relax.relax_muscle_contacts(6)
    after_skin = relax.fit_skin(0)
    print(f"Anatomy relaxation: exposed samples after skin passes {before_skin} -> {after_skin}; new muscle intersections {contacts}.", file=sys.stderr)
    return _scope_seam(relax.points.numpy(), counts, skin, skin_faces, scale), contacts


def _hypertrophy_responsiveness(name: str, *, global_apply: bool = False) -> float:
    """Anatomical hypertrophy responsiveness by muscle class.

    Ensures natural proportions from 100% -> 250% -> 800%:
      - Passive connective tissue (fascia/aponeurosis/tendon/ligament): 0.0
      - Mimetic facial expression & hyoid/laryngeal/ocular/tongue muscles:
        0.0 on global Apply All (keeps eyes, cheeks, and chin human at 250%-800%),
        0.35 when explicitly brushed locally.
      - Masticatory jaw muscles (masseter, temporalis, pterygoid):
        subtle 0.22 on global Apply All (stronger jawline without temple balloons),
        0.65 when brushed locally.
      - Deep stabilizers, intercostals, multi-tendon deep forearm/calf flexors,
        and intrinsic hand/foot muscles: 0.22 so deep muscles never burst through
        superficial prime movers.
      - Prime superficial movers (pecs, delts, traps, lats, biceps, triceps,
        abs, erector spinae, gluteus maximus, quads, hamstrings, gastrocnemius): 1.00.
      - Secondary superficial movers (neck SCM, obliques, serratus, gluteus medius,
        soleus, superficial forearms/shins, adductors): 0.68.
    """
    n = str(name or "").lower()
    if any(tok in n for tok in ("fascia", "aponeurosis", "retinaculum", "ligament", "sheath", "tendon")):
        return 0.0
    if any(tok in n for tok in (
        "orbicularis", "zygomaticus", "frontalis", "occipitofrontalis", "epicranius",
        "corrugator", "procerus", "nasalis", "depressor_septi", "levator_labii",
        "depressor_labii", "depressor_anguli", "levator_anguli", "risorius",
        "mentalis", "buccinator", "auricularis", "platysma", "mylohyoid",
        "geniohyoid", "digastric", "stylohyoid", "sternohyoid", "sternothyroid",
        "thyrohyoid", "omohyoid", "hyoglossus", "genioglossus", "styloglossus",
        "pharyngeal", "palat", "crico", "arytenoid", "vocalis",
        "rectus_of_eye", "oblique_of_eye", "levator_palpebrae",
    )):
        return 0.0 if global_apply else 0.35
    if any(tok in n for tok in ("masseter", "temporalis", "pterygoid")):
        return 0.22 if global_apply else 0.65
    if any(tok in n for tok in (
        "gluteus_minimus", "piriformis", "obturator", "gemellus", "quadratus_femoris",
        "iliacus", "psoas", "pectineus", "intercostal", "subcostal",
        "transversus_thoracis", "transversus_abdominis", "internal_abdominal_oblique",
        "quadratus_lumborum", "multifidus", "rotatores", "interspinal", "intertransvers",
        "semispinalis", "spinalis_capitis", "spinalis_cervicis",
        "longissimus_capitis", "longissimus_cervicis", "iliocostalis_cervicis",
        "splenius_capitis", "splenius_cervicis",
        "subscapularis", "popliteus", "plantaris", "anconeus", "pronator_quadratus",
        "supinator", "flexor_digitorum_profundus", "flexor_pollicis_longus",
        "flexor_digitorum_longus", "flexor_hallucis_longus", "extensor_indicis",
        "extensor_pollicis", "abductor_pollicis", "adductor_pollicis", "opponens",
        "lumbrical", "interosse", "palmar", "plantar", "abductor_hallucis",
        "adductor_hallucis", "flexor_digitorum_brevis", "extensor_digitorum_brevis",
        "flexor_hallucis_brevis", "abductor_digiti_minimi", "flexor_digiti_minimi",
        "longus_colli", "longus_capitis", "rectus_capitis", "obliquus_capitis",
        "scalene", "levator_scapulae", "serratus_posterior", "pectoralis_minor",
        "coracobrachialis", "subclavius",
    )):
        return 0.22
    if "sternocleidomastoid" in n:
        return 0.40
    if "ascending_part_of_trapezius" in n:
        return 0.78
    if "clavicular_part_of_deltoid" in n:
        return 0.85
    if "gastrocnemius" in n:
        return 0.82
    if any(tok in n for tok in ("soleus", "tibialis_", "fibularis_", "perone")):
        return 0.42
    if any(tok in n for tok in (
        "pectoralis_major", "deltoid", "trapezius", "latissimus_dorsi", "teres_major",
        "biceps_brachii", "brachialis", "triceps_brachii", "rectus_abdominis",
        "erector_spinae", "iliocostalis_thoracis", "iliocostalis_lumborum",
        "longissimus_thoracis", "spinalis_thoracis",
        "gluteus_maximus", "rectus_femoris", "vastus_", "biceps_femoris",
        "semitendinosus", "semimembranosus",
    )):
        return 1.00
    if any(tok in n for tok in (
        "external_abdominal_oblique",
        "serratus_anterior", "gluteus_medius", "tensor_fasciae_latae", "sartorius",
        "gracilis", "adductor_",
        "brachioradialis", "pronator_teres", "flexor_carpi", "extensor_carpi",
        "flexor_digitorum_superficialis", "extensor_digitorum", "extensor_digiti_minimi",
        "teres_minor", "infraspinatus", "supraspinatus", "rhomboid",
    )):
        return 0.68
    return 0.75


def _muscle_sibling_group(name: str):
    """Identify multi-part superficial Z-Anatomy muscles that are split across
    sibling meshes (e.g. ascending/transverse/descending trapezius, 3-part
    deltoid, 3-part pectoralis major) so their Poisson attachment distance is
    solved seamlessly across their shared internal borders.
    """
    from anatomy_fit import anatomical_name
    an = anatomical_name(str(name or ""))
    side = an[-1] if an.endswith(("_l", "_r")) else ""
    if not side:
        return None
    for base in ("trapezius", "deltoid", "pectoralis_major"):
        if base in an:
            return (base, side)
    return None


class MuscleGrowthLimits:
    """Cache directional clearance once; subsequent growth is a bounded offset.

    Adjacent muscles each reserve half of their available separation. Bone and
    cartilage reserve the full gap. This is a local envelope approximation,
    with no iterative multi-body collision relaxation during sculpting.
    """

    MIN_SCALE = 0.0

    def __init__(self, bodies, skin, skin_faces, device, *, head=False):
        self.wp = wp = _warp_runtime()
        self.device = device
        self.bodies = [b for b in bodies if b.kind in ("muscle", "bone", "cartilage") and len(b.tris)]
        self.meshes = {}
        self.limits = {}
        self.atrophy = {}
        self.hypertrophy = {}
        self.hypertrophy_alpha = {}
        self._sibling_mobility_cache = {}
        self._sibling_trans_width = {}
        self._sibling_groups = {}
        for b in self.bodies:
            if b.kind == "muscle" and b.rest_verts is not None and len(b.rest_verts):
                grp = _muscle_sibling_group(getattr(b, "name", ""))
                if grp is not None:
                    self._sibling_groups.setdefault(grp, []).append(b)
        self.growth_controls = {}
        self.growth_meshes = {}
        self.guards = {}
        skin_arr = np.asarray(skin, dtype=np.float64) if skin is not None and len(skin) else None
        if skin_arr is not None and np.isfinite(skin_arr).all():
            self.body_size = max(float(np.max(skin_arr.max(axis=0) - skin_arr.min(axis=0))), 1e-4)
        else:
            self.body_size = 1.0
        self.bounds = {id(b): (b.rest_verts.min(axis=0), b.rest_verts.max(axis=0))
                       for b in self.bodies if b.rest_verts is not None}
        self.skin = None
        self.bulge = .012 if head else .028
        if skin_faces is not None and len(skin_faces):
            vertices, faces = close_skin_seam(skin, skin_faces)
            self.skin = self._mesh(vertices, faces)

        @wp.kernel
        def measure(points: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3),
                    ids: wp.array(dtype=wp.uint64), low: wp.array(dtype=wp.vec3), high: wp.array(dtype=wp.vec3),
                    share: wp.array(dtype=float), skin_id: wp.uint64, bulge: float, maximum: float,
                    result: wp.array(dtype=float)):
            i = wp.tid()
            p = points[i]
            d = wp.normalize(directions[i])
            cap = maximum
            for j in range(ids.shape[0]):
                end = p + d * cap
                lo = low[j]
                hi = high[j]
                if wp.max(p[0], end[0]) < lo[0] or wp.min(p[0], end[0]) > hi[0] or wp.max(p[1], end[1]) < lo[1] or wp.min(p[1], end[1]) > hi[1] or wp.max(p[2], end[2]) < lo[2] or wp.min(p[2], end[2]) > hi[2]:
                    continue
                origin = p
                travel = float(0.0)
                if p[0] >= lo[0] and p[0] <= hi[0] and p[1] >= lo[1] and p[1] <= hi[1] and p[2] >= lo[2] and p[2] <= hi[2]:
                    near = wp.mesh_query_point_sign_normal(ids[j], p, maximum)
                    if near.result and near.sign < 0.0:
                        surface = wp.mesh_eval_position(ids[j], near.face, near.u, near.v)
                        # Existing template overlaps can relax outward, but
                        # growth deeper into the neighbouring tissue is blocked.
                        if wp.dot(surface - p, d) < -0.0001:
                            cap = 0.0
                            break
                        leave = wp.mesh_query_ray(ids[j], p, d, cap)
                        if leave.result and leave.sign < 0.0:
                            travel = leave.t + .0003
                            origin = p + travel * d
                        else:
                            continue
                if travel < cap:
                    hit = wp.mesh_query_ray(ids[j], origin, d, cap - travel)
                    if hit.result and hit.sign > 0.0:
                        cap = wp.min(cap, travel + wp.max(0.0, hit.t - .0003) * share[j])
            if skin_id != wp.uint64(0) and cap > 0.0:
                hit = wp.mesh_query_ray(skin_id, p, d, maximum)
                if hit.result and hit.sign < 0.0:
                    cap = wp.min(cap, hit.t + bulge)
            result[i] = cap

        self.measure = measure

    def _mesh(self, points, tris):
        wp = self.wp
        return wp.Mesh(points=wp.array(np.ascontiguousarray(points, dtype=np.float32), dtype=wp.vec3, device=self.device),
                       indices=wp.array(np.asarray(tris, dtype=np.int32).ravel(), dtype=wp.int32, device=self.device))

    def _rest_mesh(self, body):
        mesh = self.meshes.get(id(body))
        if mesh is None:
            mesh = getattr(body, "_growth_rest_mesh", None)
            if mesh is None:
                mesh = self._mesh(body.rest_verts if body.rest_verts is not None else body.verts, body.tris)
            self.meshes[id(body)] = mesh
        return mesh

    def _guard(self, body) -> GeometryAcceptanceGuard:
        key = id(body)
        guard = self.guards.get(key)
        if guard is None:
            rest = body.rest_verts if body.rest_verts is not None else body.verts
            guard = GeometryAcceptanceGuard(
                rest,
                body_size=self.body_size,
                tris=body.tris,
                max_step_travel_ratio=0.06,
                max_total_travel_ratio=0.35,
                max_edge_stretch=3.5,
                min_edge_ratio=0.0,
                min_tri_area_ratio=0.02,
            )
            self.guards[key] = guard
        return guard

    def _clearance(self, body, directions, maximum):
        wp = self.wp
        key = id(body)
        if key in self.limits:
            return self.limits[key]
        rest = body.rest_verts
        lo = rest.min(axis=0) - maximum
        hi = rest.max(axis=0) + maximum
        neighbors = [b for b in self.bodies if b is not body and id(b) in self.bounds and
                     np.all(self.bounds[id(b)][0] <= hi) and np.all(self.bounds[id(b)][1] >= lo)]
        meshes = [self._rest_mesh(b) for b in neighbors]
        ids = wp.array([m.id for m in meshes], dtype=wp.uint64, device=self.device)
        lows = wp.array(np.asarray([self.bounds[id(b)][0] for b in neighbors], dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=self.device)
        highs = wp.array(np.asarray([self.bounds[id(b)][1] for b in neighbors], dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=self.device)
        shares = wp.array([.5 if b.kind == "muscle" else 1.0 for b in neighbors], dtype=float, device=self.device)
        points = wp.array(rest, dtype=wp.vec3, device=self.device)
        dirs = wp.array(np.ascontiguousarray(directions, dtype=np.float32), dtype=wp.vec3, device=self.device)
        caps = wp.zeros(len(rest), dtype=float, device=self.device)
        wp.launch(self.measure, dim=len(rest), inputs=[points, dirs, ids, lows, highs, shares,
                  self.skin.id if self.skin is not None else wp.uint64(0), self.bulge, float(maximum), caps], device=self.device)
        result = np.maximum(caps.numpy(), 0.0)
        # Fade constrained edges into the belly without ever increasing the
        # available clearance calculated for an individual vertex.
        t = np.asarray(body.tris, dtype=np.int32).reshape(-1, 3)
        edges = np.unique(np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), axis=1), axis=0)
        a, b = np.concatenate((edges[:, 0], edges[:, 1])), np.concatenate((edges[:, 1], edges[:, 0]))
        degree = np.maximum(np.bincount(a, minlength=len(rest)), 1)
        average = np.bincount(a, weights=result[b], minlength=len(rest)) / degree
        result = np.minimum(result, .75 * result + .25 * average).astype(np.float32)
        reference = rest[t]
        normal = np.cross(reference[:, 1] - reference[:, 0], reference[:, 2] - reference[:, 0])
        edge_length = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1)
        self.limits[key] = (result, t, edges, normal, edge_length)
        return self.limits[key]

    def _atrophy_field(self, body):
        key = id(body)
        if key in self.atrophy:
            return self.atrophy[key]
        rest = body.rest_verts
        faces = np.asarray(body.tris, dtype=np.int32).reshape(-1, 3)
        edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
        center = rest.mean(axis=0)
        axis = np.asarray(body.fiber_axis, dtype=np.float64)
        axis /= max(np.linalg.norm(axis), 1e-8)
        local = rest - center
        longitudinal = local @ axis
        transverse = local - longitudinal[:, None] * axis
        _, basis = np.linalg.eigh(transverse.T @ transverse)
        width = basis[:, -1]
        thin = np.cross(axis, width)
        coords = np.column_stack((longitudinal, local @ width, local @ thin))
        span = max(float(np.ptp(longitudinal)), 1e-8)
        u = (longitudinal - longitudinal.min()) / span
        bins = np.minimum((u * 20).astype(int), 19)
        counts = np.bincount(bins, minlength=20)
        valid = counts > 0
        centers = np.column_stack([
            np.interp(np.arange(20), np.flatnonzero(valid),
                      (np.bincount(bins, weights=coords[:, k], minlength=20) /
                       np.maximum(counts, 1))[valid])
            for k in (1, 2)
        ])
        for _ in range(3):
            centers[1:-1] = .25 * centers[:-2] + .5 * centers[1:-1] + .25 * centers[2:]
        section = np.column_stack([np.interp(u * 20 - .5, np.arange(20), centers[:, k])
                                   for k in range(2)])
        width_delta = section[:, 0] - coords[:, 1]
        thin_delta = section[:, 1] - coords[:, 2]
        # Broad muscles retain the width of their anatomical sheet while
        # contracting primarily through its thickness.
        if np.std(coords[:, 2]) < .4 * max(np.std(coords[:, 1]), 1e-8):
            width_delta *= .25
            # Estimate the curved sheet's local mid-surface using a second
            # transverse coordinate instead of flattening it to one plane.
            v = (coords[:, 1] - coords[:, 1].min()) / max(float(np.ptp(coords[:, 1])), 1e-8)
            cells = bins * 12 + np.minimum((v * 12).astype(int), 11)
            n = np.bincount(cells, minlength=240)
            z = np.bincount(cells, weights=coords[:, 2], minlength=240) / np.maximum(n, 1)
            grid = np.indices((20, 12)).reshape(2, -1).T
            filled = np.flatnonzero(n)
            nearest = filled[np.argmin(np.sum((grid[:, None] - grid[filled][None, :]) ** 2, axis=2), axis=1)]
            z = z[nearest].reshape(20, 12)
            for _ in range(3):
                pad = np.pad(z, 1, mode="edge")
                z = .5 * z + .125 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
            x = np.clip(u * 20 - .5, 0, 19)
            y = np.clip(v * 12 - .5, 0, 11)
            i, j = x.astype(int), y.astype(int)
            dx, dy = x - i, y - j
            ii, jj = np.minimum(i + 1, 19), np.minimum(j + 1, 11)
            mid = (1-dx)*((1-dy)*z[i,j] + dy*z[i,jj]) + dx*((1-dy)*z[ii,j] + dy*z[ii,jj])
            thin_delta = mid - coords[:, 2]
        mobility = np.clip(np.minimum(u, 1-u) / .15, 0, 1)
        weights = getattr(body, "attachment_weights", None)
        if weights is not None and len(weights) == len(rest):
            mobility *= np.clip((.85 - np.asarray(weights)) / .45, 0, 1)
        mobility = mobility * mobility * (3 - 2 * mobility)
        collapse = (width_delta[:, None]*width + thin_delta[:, None]*thin) * mobility[:, None]

        # Use opposing surface intersections to measure actual local thickness
        # in a curved muscle. The deep wall remains seated and the superficial
        # wall approaches it. Blend by geometric slenderness so cylindrical
        # bellies continue to contract around their longitudinal centreline.
        surface_normals = getattr(body, "_growth_surface_normals", None)
        skin_normals = getattr(body, "_growth_skin_normals", None)
        if surface_normals is not None and skin_normals is not None:
            wp = self.wp
            if not hasattr(self, "measure_thickness"):
                @wp.kernel
                def measure_thickness(points: wp.array(dtype=wp.vec3),
                                      normals: wp.array(dtype=wp.vec3),
                                      mesh: wp.uint64, maximum: float,
                                      thickness: wp.array(dtype=float)):
                    i = wp.tid()
                    d = -wp.normalize(normals[i])
                    origin = points[i] + d * .00005
                    hit = wp.mesh_query_ray(mesh, origin, d, maximum)
                    # Fitted anatomy meshes may have inconsistent winding.
                    # Accept the opposite wall independently of the sign;
                    # reject immediate self-intersections.
                    if hit.result and hit.t > .0001:
                        thickness[i] = hit.t + .00005
                self.measure_thickness = measure_thickness
            maximum = max(float(np.ptp(rest, axis=0).max()), .001)
            facing = np.einsum("ij,ij->i", surface_normals, skin_normals)
            # Trace across the sheet in the local body-normal direction.
            # This pairs superficial and deep surfaces even on curved ribs.
            ray_normals = np.where((np.abs(facing) > .35)[:, None],
                                   skin_normals * np.sign(facing)[:, None], surface_normals)
            local_depth = wp.zeros(len(rest), dtype=float, device=self.device)
            wp.launch(self.measure_thickness, dim=len(rest), inputs=[
                wp.array(rest, dtype=wp.vec3, device=self.device),
                wp.array(np.ascontiguousarray(ray_normals, dtype=np.float32), dtype=wp.vec3, device=self.device),
                self._rest_mesh(body).id, maximum, local_depth], device=self.device)
            depth = local_depth.numpy()
            # Relative thickness to the transverse and longitudinal extent
            # identifies sheets even when their global curvature obscures PCA.
            width_span = max(float(np.percentile(coords[:, 1], 95) - np.percentile(coords[:, 1], 5)), .001)
            thickness_ratio = depth / max(min(span, width_span), .001)
            sheet = np.clip((.75 - thickness_ratio) / .45, 0.0, 1.0)
            sheet *= np.clip((np.abs(facing) - .15) / .35, 0.0, 1.0)
            sheet[depth <= 0.0] = 0.0
            superficial = np.clip((facing + .1) / .75, 0.0, 1.0)
            # True attachment weights are retained; mere proximity to the
            # skeleton on the deep wall does not freeze the opposite wall.
            # Proximity-derived weights are not full tendon pins.
            # A superficial wall above a contacted deep wall must still thin.
            thinning_mobility = np.clip(np.minimum(u, 1-u) / .10, 0, 1)
            thinning_mobility = thinning_mobility**2 * (3 - 2*thinning_mobility)
            if weights is not None and len(weights) == len(rest):
                thinning_mobility *= np.clip((1.0 - np.asarray(weights)) / .025, 0, 1)
            wall = -ray_normals * (depth * superficial * thinning_mobility)[:, None]
            a, b = np.concatenate((edges[:, 0], edges[:, 1])), np.concatenate((edges[:, 1], edges[:, 0]))
            degree = np.maximum(np.bincount(a, minlength=len(rest)), 1)
            for _ in range(2):
                average = np.bincount(a, weights=sheet[b], minlength=len(rest)) / degree
                sheet = .65 * sheet + .35 * average
            collapse = collapse * (1.0 - sheet[:, None]) + wall * sheet[:, None]

            # Settle the entire thinning sheet toward its underlying skeletal
            # envelope. The ray is taken along the local body normal, so
            # curved ribs, pelvis and other supporting surfaces determine the
            # result without muscle-name or body-region rules.
            if not hasattr(self, "_support_mesh"):
                skeleton = [b for b in self.bodies if b.kind in ("bone", "cartilage")
                            and b.rest_verts is not None and len(b.tris)]
                self._support_mesh = None
                if skeleton:
                    offsets = np.cumsum([0] + [len(b.rest_verts) for b in skeleton[:-1]])
                    self._support_mesh = self._mesh(
                        np.concatenate([b.rest_verts for b in skeleton]),
                        np.concatenate([np.asarray(b.tris).reshape(-1, 3) + offset
                                        for b, offset in zip(skeleton, offsets)]))
            if self._support_mesh is not None:
                if not hasattr(self, "measure_support"):
                    @wp.kernel
                    def measure_support(points: wp.array(dtype=wp.vec3),
                                        normals: wp.array(dtype=wp.vec3),
                                        support: wp.uint64, maximum: float,
                                        distances: wp.array(dtype=float),
                                        hits: wp.array(dtype=float)):
                        i = wp.tid()
                        direction = -wp.normalize(normals[i])
                        hit = wp.mesh_query_ray(support, points[i], direction, maximum)
                        if hit.result:
                            if hit.sign > 0.0:
                                distances[i] = wp.max(0.0, hit.t - .0007)
                            hits[i] = 1.0
                        else:
                            # At a narrow intercostal gap the normal ray can
                            # miss. A nearby support with a small lateral
                            # offset supplies a conservative local fallback.
                            near = wp.mesh_query_point_no_sign(support, points[i], maximum)
                            if near.result:
                                surface = wp.mesh_eval_position(support, near.face, near.u, near.v)
                                offset = surface - points[i]
                                inward = wp.dot(offset, direction)
                                lateral = wp.length(offset - direction * inward)
                                if inward > 0.0 and lateral < wp.min(.012, .6*inward + .002):
                                    distances[i] = wp.max(0.0, inward - .0007)
                                    hits[i] = .85
                    self.measure_support = measure_support
                search = min(.085, max(.012, .80 * min(span, width_span)))
                support_depth = wp.zeros(len(rest), dtype=float, device=self.device)
                support_hit = wp.zeros(len(rest), dtype=float, device=self.device)
                wp.launch(self.measure_support, dim=len(rest), inputs=[
                    wp.array(rest, dtype=wp.vec3, device=self.device),
                    wp.array(skin_normals, dtype=wp.vec3, device=self.device),
                    self._support_mesh.id, float(search), support_depth, support_hit], device=self.device)
                distance = support_depth.numpy()
                hit = support_hit.numpy()
                # Interpolate short unsupported intervals, e.g. between
                # neighbouring ribs. Leave unconnected abdominal cavities
                # unsupported rather than seeking a distant bone.
                influence = hit.copy()
                for _ in range(5):
                    total = np.bincount(a, weights=influence[b], minlength=len(rest))
                    average = np.bincount(a, weights=(distance * influence)[b], minlength=len(rest))
                    missing = (hit == 0) & (total > 1e-6)
                    distance[missing] = average[missing] / total[missing]
                    influence[missing] = .65 * total[missing] / degree[missing]
                # The fitted contact weights include ordinary bone proximity.
                # Treat such contacts as sliding support, while retaining the
                # explicit full-weight anchors and longitudinal attachment taper.
                settle_mobility = np.clip(np.minimum(u, 1-u) / .15, 0, 1)
                settle_mobility = settle_mobility**2 * (3 - 2*settle_mobility)
                if weights is not None and len(weights) == len(rest):
                    settle_mobility *= np.clip((1.0 - np.asarray(weights)) / .025, 0, 1)
                # Preserve residual thickness on the superficial wall and
                # pull only inwards, with local curvature retained.
                residual = .6e-3 + self.MIN_SCALE * depth * superficial
                travel = np.maximum(distance - residual, 0.0) * settle_mobility
                inward = np.maximum(-np.einsum("ij,ij->i", collapse, skin_normals), 0.0)
                extra = np.maximum(travel - inward, 0.0)
                # A broad sheet may be curved enough that its global PCA
                # thickness looks large. Use geometric evidence of a nearby
                # support and a coherent local surface, not PCA alone.
                broad = np.clip(1.0 - depth / max(min(span, width_span), .001), 0.0, 1.0)
                # Supported sheet vertices follow the underlying contour
                # directly. Preserve the centreline path for thick bellies.
                blend = np.clip(np.maximum(sheet, broad * np.abs(facing)) * 1.5, 0.0, 1.0) * influence
                settle = extra * blend
                for _ in range(2):
                    avg = np.bincount(a, weights=settle[b], minlength=len(rest)) / degree
                    settle = np.minimum(extra, .90 * settle + .10 * avg)
                collapse -= skin_normals * settle[:, None]

        # Test the contraction path against bones and cartilage so atrophy
        # cannot move the muscle through its supporting skeleton.
        length = np.linalg.norm(collapse, axis=1)
        maximum = float(length.max())
        if maximum > 1e-8:
            wp = self.wp
            lo, hi = rest.min(axis=0)-maximum, rest.max(axis=0)+maximum
            neighbors = [b for b in self.bodies if b.kind in ("bone", "cartilage") and id(b) in self.bounds
                         and np.all(self.bounds[id(b)][0] <= hi) and np.all(self.bounds[id(b)][1] >= lo)]
            if neighbors:
                meshes = [self._rest_mesh(b) for b in neighbors]
                ids = wp.array([m.id for m in meshes], dtype=wp.uint64, device=self.device)
                lows = wp.array(np.asarray([self.bounds[id(b)][0] for b in neighbors], dtype=np.float32), dtype=wp.vec3, device=self.device)
                highs = wp.array(np.asarray([self.bounds[id(b)][1] for b in neighbors], dtype=np.float32), dtype=wp.vec3, device=self.device)
                shares = wp.array(np.ones(len(neighbors), dtype=np.float32), dtype=float, device=self.device)
                points = wp.array(rest, dtype=wp.vec3, device=self.device)
                dirs = wp.array(np.asarray(collapse / np.maximum(length[:, None], 1e-8), dtype=np.float32), dtype=wp.vec3, device=self.device)
                caps = wp.zeros(len(rest), dtype=float, device=self.device)
                wp.launch(self.measure, dim=len(rest), inputs=[points, dirs, ids, lows, highs, shares,
                          wp.uint64(0), 0., maximum, caps], device=self.device)
                factor = np.clip(caps.numpy() / np.maximum(length, 1e-8), 0, 1)
                a, b = np.concatenate((edges[:,0], edges[:,1])), np.concatenate((edges[:,1], edges[:,0]))
                degree = np.maximum(np.bincount(a, minlength=len(rest)), 1)
                for _ in range(1):
                    average = np.bincount(a, weights=factor[b], minlength=len(rest)) / degree
                    factor = np.minimum(factor, .9 * factor + .1 * average)
                collapse *= factor[:, None]
        self.atrophy[key] = collapse.astype(np.float32)
        return self.atrophy[key]

    @staticmethod
    def _bounded_amplitude(caps, edges, edge_length, slope):
        """Largest geodesically Lipschitz field below all collision limits."""
        count = len(caps)
        left, right = edges[:, 0], edges[:, 1]
        lengths = np.maximum(edge_length, 1e-7) * slope
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import dijkstra
            # A virtual source with a link of length caps[i] to each vertex
            # computes the minimum of every cap plus geodesic distance.
            rows = np.concatenate((left, right, np.full(count, count)))
            cols = np.concatenate((right, left, np.arange(count)))
            weights = np.concatenate((lengths, lengths, caps + 1e-10))
            graph = coo_matrix((weights, (rows, cols)), shape=(count+1, count+1)).tocsr()
            result = dijkstra(graph, directed=True, indices=count)[:count] - 1e-10
            return np.maximum(0.0, np.minimum(caps, result)).astype(np.float32)
        except ImportError:
            # Parallel local relaxation is a dependency-free fallback.
            result = caps.copy()
            for _ in range(96):
                previous = result.copy()
                np.minimum.at(result, left, previous[right] + lengths)
                np.minimum.at(result, right, previous[left] + lengths)
                if np.max(previous-result) < 1e-7:
                    break
            return result

    def _measure_backcast_thickness(self, body, rest, vn, e_a, e_b, deg, comp_ids, n_comp, fallback_full):
        """Backcast along -vn into the muscle's rest BVH to measure true wall-to-wall thickness.

        Rejects glancing/lengthwise rays along curved sheets using an opposite-wall
        normal alignment check (|dot(hit_normal, -vn)| >= 0.45) and per-component
        robust outlier filtering relative to each component's own median wall thickness.
        """
        n_v = len(rest)
        if n_v == 0 or self.wp is None:
            return np.asarray(fallback_full, dtype=np.float64)
        wp = self.wp
        if not hasattr(self, "measure_thickness_aligned"):
            @wp.kernel
            def measure_thickness_aligned(
                points: wp.array(dtype=wp.vec3),
                normals: wp.array(dtype=wp.vec3),
                mesh: wp.uint64,
                maximum: float,
                thickness: wp.array(dtype=float),
            ):
                i = wp.tid()
                d = -wp.normalize(normals[i])
                origin = points[i] + d * 0.00005
                hit = wp.mesh_query_ray(mesh, origin, d, maximum)
                if hit.result and hit.t > 0.0001:
                    hn = wp.mesh_eval_face_normal(mesh, hit.face)
                    # Accept only true opposite-wall hits (within ~63 deg of normal);
                    # reject grazing lengthwise rays sliding along curved sheets/rims.
                    if wp.abs(wp.dot(hn, d)) >= 0.45:
                        thickness[i] = hit.t + 0.00005
            self.measure_thickness_aligned = measure_thickness_aligned

        max_ray = float(np.clip(np.max(fallback_full) * 2.5, 0.01, max(float(np.ptp(rest, axis=0).max()), 0.01)))
        local_depth = wp.zeros(n_v, dtype=float, device=self.device)
        wp.launch(
            self.measure_thickness_aligned,
            dim=n_v,
            inputs=[
                wp.array(np.ascontiguousarray(rest, dtype=np.float32), dtype=wp.vec3, device=self.device),
                wp.array(np.ascontiguousarray(vn, dtype=np.float32), dtype=wp.vec3, device=self.device),
                self._rest_mesh(body).id,
                max_ray,
                local_depth,
            ],
            device=self.device,
        )
        measured = local_depth.numpy().astype(np.float64)
        hit_mask = np.isfinite(measured) & (measured > 0.0002) & (measured <= fallback_full * 2.2)

        # Per-component robust outlier rejection: on curved C-shaped or cup-shaped
        # sheets (obliques, intercostals, soleus, gluteus medius, temporalis),
        # global PCA thickness overestimates wall depth; reject any grazing ray
        # exceeding 2.1x median / 1.45x p80 of the component's own wall hits.
        comp_fallback = np.asarray(fallback_full, dtype=np.float64).copy()
        for cid in range(n_comp):
            cmask = comp_ids == cid
            valid_c = hit_mask & cmask
            if np.count_nonzero(valid_c) >= 6:
                vals_c = measured[valid_c]
                p50 = float(np.median(vals_c))
                p80 = float(np.percentile(vals_c, 80))
                upper = max(p50 * 2.1, p80 * 1.45, 0.002)
                hit_mask[cmask & (measured > upper)] = False
                comp_fallback[cmask] = min(float(np.median(comp_fallback[cmask])), p50)

        if not np.any(hit_mask):
            return comp_fallback

        # Fill missed/rim vertices smoothly from neighboring valid opposite-wall hits
        val = np.where(hit_mask, measured, 0.0)
        w = hit_mask.astype(np.float64)
        for _ in range(8):
            sum_v = np.bincount(e_a, weights=val[e_b], minlength=n_v)
            sum_w = np.bincount(e_a, weights=w[e_b], minlength=n_v)
            fill = (~hit_mask) & (sum_w > 1e-6)
            val = np.where(fill, sum_v / np.maximum(sum_w, 1e-6), val)
            w = np.where(fill, 1.0, w)
        thickness = np.where(w > 0.5, val, comp_fallback)
        return thickness

    @staticmethod
    def _screened_poisson_smooth(pts_c, edges_c, values, sigma):
        """Physical-scale screened-Poisson diffusion (M + alpha*(M - W)) u = M f.

        Resolution-independent low-pass filter on a mesh component with
        characteristic spatial radius `sigma` (meters). Uses inverse-edge-length
        symmetric weights so dense sculpted areas and coarse areas diffuse at
        the same physical scale without needing arbitrary iteration counts.
        """
        n_c = len(pts_c)
        if n_c < 4 or len(edges_c) == 0 or sigma <= 1e-6:
            return values.copy()
        u_e = edges_c[:, 0]
        v_e = edges_c[:, 1]
        el = np.linalg.norm(pts_c[v_e] - pts_c[u_e], axis=1)
        h_mean = float(np.median(el[el > 1e-7])) if np.any(el > 1e-7) else 0.005
        alpha = float(np.clip((sigma / max(h_mean, 1e-4)) ** 2, 0.25, 2500.0))
        w_e = 1.0 / np.maximum(el, h_mean * 0.25)
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.linalg import spsolve
            rows = np.concatenate((u_e, v_e))
            cols = np.concatenate((v_e, u_e))
            w_sym = np.concatenate((w_e, w_e))
            diag_m = np.bincount(rows, weights=w_sym, minlength=n_c)
            diag_m = np.maximum(diag_m, 1e-8)
            # A = (1 + alpha) * M - alpha * W  (strictly SPD)
            a_rows = np.concatenate((np.arange(n_c, dtype=np.int32), rows))
            a_cols = np.concatenate((np.arange(n_c, dtype=np.int32), cols))
            a_vals = np.concatenate(((1.0 + alpha) * diag_m, -alpha * w_sym))
            A = coo_matrix((a_vals, (a_rows, a_cols)), shape=(n_c, n_c)).tocsc()
            rhs = diag_m[:, None] * values if values.ndim == 2 else diag_m * values
            sol = spsolve(A, rhs)
            if np.all(np.isfinite(sol)):
                return np.asarray(sol, dtype=np.float64)
        except Exception:
            pass
        # Dependency-free fallback: damped Jacobi relaxation
        out = values.copy().astype(np.float64)
        rows = np.concatenate((u_e, v_e))
        cols = np.concatenate((v_e, u_e))
        w_sym = np.concatenate((w_e, w_e))
        diag_m = np.maximum(np.bincount(rows, weights=w_sym, minlength=n_c), 1e-8)
        iters = int(np.clip(round(alpha * 1.5), 4, 48))
        for _ in range(iters):
            if out.ndim == 2:
                avg = np.column_stack([
                    np.bincount(rows, weights=w_sym * out[cols, c], minlength=n_c) / diag_m
                    for c in range(out.shape[1])
                ])
            else:
                avg = np.bincount(rows, weights=w_sym * out[cols], minlength=n_c) / diag_m
            out = 0.5 * out + 0.5 * avg
        return out

    @staticmethod
    def _poisson_attachment_distance(pts_c, edges_c, anchor_mask):
        """Harmonic/Poisson membrane distance from attachments: 0 at every
        attachment, smoothly peaking at 1.0 at the medial point between all
        attachments (C-infinity smooth, zero Dijkstra medial-axis kinks).

        Solves and normalizes strictly per connected component so a stray or
        weakly-anchored sub-component can never distort normalization on the
        primary belly.
        """
        n_c = len(pts_c)
        if n_c < 4 or len(edges_c) == 0:
            return (~anchor_mask).astype(np.float64) if anchor_mask is not None else np.ones(n_c, dtype=np.float64)
        u_all = edges_c[:, 0]
        v_all = edges_c[:, 1]
        valid_e = u_all != v_all
        if not np.any(valid_e):
            return (~anchor_mask).astype(np.float64)
        u_all, v_all = u_all[valid_e], v_all[valid_e]
        out = np.zeros(n_c, dtype=np.float64)
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            from scipy.sparse.linalg import spsolve
            adj = coo_matrix(
                (np.ones(2 * len(u_all), dtype=np.int8), (np.concatenate((u_all, v_all)), np.concatenate((v_all, u_all)))),
                shape=(n_c, n_c),
            )
            n_sub, sub_ids = connected_components(adj, directed=False)
            e_sub = sub_ids[u_all]
            for sid in range(n_sub):
                s_idx = np.flatnonzero(sub_ids == sid)
                ns = len(s_idx)
                if ns < 4:
                    continue
                g2l = np.full(n_c, -1, dtype=np.int32)
                g2l[s_idx] = np.arange(ns, dtype=np.int32)
                em = e_sub == sid
                if not np.any(em):
                    continue
                ue = g2l[u_all[em]]
                ve = g2l[v_all[em]]
                pts_s = pts_c[s_idx]
                anc_s = anchor_mask[s_idx].copy()
                # Guarantee every connected component has valid boundary anchors
                if np.count_nonzero(anc_s) < 2:
                    rel = pts_s - pts_s.mean(axis=0)
                    _, ev = np.linalg.eigh((rel.T @ rel) / float(ns))
                    proj = rel @ ev[:, 2]
                    u_p = (proj - proj.min()) / max(float(np.ptp(proj)), 1e-8)
                    anc_s |= (u_p <= 0.05) | (u_p >= 0.95)
                free_s = ~anc_s
                if not np.any(free_s):
                    continue
                el = np.linalg.norm(pts_s[ve] - pts_s[ue], axis=1)
                h_mean = float(np.median(el[el > 1e-7])) if np.any(el > 1e-7) else 0.005
                w_e = 1.0 / np.maximum(el, h_mean * 0.25)
                rows = np.concatenate((ue, ve))
                cols = np.concatenate((ve, ue))
                w_sym = np.concatenate((w_e, w_e))
                diag_m = np.maximum(np.bincount(rows, weights=w_sym, minlength=ns), 1e-8)
                free_idx = np.flatnonzero(free_s)
                n_free = len(free_idx)
                f_map = np.full(ns, -1, dtype=np.int32)
                f_map[free_idx] = np.arange(n_free, dtype=np.int32)
                keep_e = free_s[rows] & free_s[cols]
                fr = f_map[rows[keep_e]]
                fc = f_map[cols[keep_e]]
                fw = -w_sym[keep_e]
                a_rows = np.concatenate((np.arange(n_free, dtype=np.int32), fr))
                a_cols = np.concatenate((np.arange(n_free, dtype=np.int32), fc))
                a_vals = np.concatenate((diag_m[free_idx] + 1e-10, fw))
                A = coo_matrix((a_vals, (a_rows, a_cols)), shape=(n_free, n_free)).tocsc()
                rhs = diag_m[free_idx] * (h_mean * h_mean)
                sol = spsolve(A, rhs)
                if np.all(np.isfinite(sol)):
                    sol_pos = np.maximum(sol, 0.0)
                    peak = float(np.percentile(sol_pos, 99)) if n_free >= 10 else float(sol_pos.max())
                    if peak > 1e-12:
                        out[s_idx[free_idx]] = np.clip(sol_pos / peak, 0.0, 1.0)
                    else:
                        out[s_idx[free_idx]] = 1.0
                else:
                    out[s_idx[free_idx]] = 1.0
            return out
        except Exception:
            pass
        return (~anchor_mask).astype(np.float64)

    def _unified_sibling_mobility(self, group_key):
        """Solve a single continuous Poisson attachment-distance field across
        sibling sub-parts of a split muscle (e.g. ascending + transverse +
        descending trapezius, 3-part deltoid, 3-part pectoralis major) by
        stitching touching internal seam vertices so internal borders never pinch.
        """
        if group_key in self._sibling_mobility_cache:
            return self._sibling_mobility_cache[group_key]
        siblings = self._sibling_groups.get(group_key, [])
        if len(siblings) < 2:
            self._sibling_mobility_cache[group_key] = {}
            return {}
        pts_list, edge_list, att_list = [], [], []
        offsets = []
        cursor = 0
        for sb in siblings:
            rv = np.asarray(sb.rest_verts, dtype=np.float64)
            n_s = len(rv)
            offsets.append((id(sb), cursor, cursor + n_s))
            pts_list.append(rv)
            sf = np.asarray(sb.tris, dtype=np.int32).reshape(-1, 3)
            if len(sf):
                se = np.concatenate((sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]), axis=0)
                se = np.unique(np.sort(se, axis=1), axis=0) + cursor
                edge_list.append(se)
            s_att = getattr(sb, "attachment_weights", None)
            if s_att is not None and len(s_att) == n_s:
                att_list.append(np.clip(np.asarray(s_att, dtype=np.float64), 0.0, 1.0))
            else:
                att_list.append(np.zeros(n_s, dtype=np.float64))
            cursor += n_s
        all_pts = np.concatenate(pts_list, axis=0)
        all_att = np.concatenate(att_list, axis=0)
        # Stitch touching sibling-part seams (vertices within 12 mm across parts)
        bridge_edges = []
        try:
            from scipy.spatial import cKDTree
            trees = [cKDTree(p) for p in pts_list]
            for i in range(len(siblings)):
                _, oi, _ = offsets[i]
                for j in range(i + 1, len(siblings)):
                    _, oj, _ = offsets[j]
                    dists, nbrs = trees[j].query(pts_list[i], k=2, distance_upper_bound=0.014)
                    if dists.ndim == 1:
                        dists, nbrs = dists[:, None], nbrs[:, None]
                    for col in range(dists.shape[1]):
                        hit = np.isfinite(dists[:, col]) & (nbrs[:, col] < len(pts_list[j]))
                        if np.any(hit):
                            li = np.flatnonzero(hit) + oi
                            lj = nbrs[hit, col] + oj
                            bridge_edges.append(np.column_stack((li, lj)).astype(np.int32))
        except Exception:
            pass
        if edge_list or bridge_edges:
            all_edges = np.concatenate(edge_list + bridge_edges, axis=0)
            all_edges = np.unique(np.sort(all_edges, axis=1), axis=0)
        else:
            all_edges = np.zeros((0, 2), dtype=np.int32)
        # Anchor true bone attachments (>=0.85, avoiding loose proximity across the
        # belly blade) plus narrow fibrous origins that have no separate bone mesh
        # in Z-Anatomy (midline ligamentum nuchae & occipital edge of trapezius).
        anchor = all_att >= 0.85
        if group_key[0] == "trapezius":
            y_top = float(all_pts[:, 1].max())
            anchor |= (np.abs(all_pts[:, 0]) <= 0.008) | (all_pts[:, 1] >= y_top - 0.014)
        if np.count_nonzero(anchor) < 6:
            # Fallback to outer extremities of the unified muscle if sparse bone contacts
            rel = all_pts - all_pts.mean(axis=0)
            _, evecs = np.linalg.eigh((rel.T @ rel) / max(len(all_pts), 1))
            proj = rel @ evecs[:, 2]
            u_all = (proj - proj.min()) / max(float(np.ptp(proj)), 1e-8)
            anchor |= (u_all <= 0.04) | (u_all >= 0.96)
        unified_mob = self._poisson_attachment_distance(all_pts, all_edges, anchor)
        # Measure the UNIFIED muscle's true transverse width so split sheets
        # (like the 3-head deltoid or 3-part trapezius) are classified by their
        # true anatomical width rather than an artificially narrow 1/3 strip!
        if len(all_pts) >= 6:
            rel_u = all_pts - all_pts.mean(axis=0)
            ev_u = np.linalg.eigvalsh((rel_u.T @ rel_u) / float(len(all_pts)))
            self._sibling_trans_width[group_key] = max(3.0 * float(np.sqrt(max(float(ev_u[1]), 1e-10))), 1e-4)
        result = {bid: unified_mob[a:b].copy() for bid, a, b in offsets}
        self._sibling_mobility_cache[group_key] = result
        return result

    def _hypertrophy_field(self, body, directions, belly, thickness):
        """Macro-normal backcast-thickness growth with Poisson attachment distance.

        Pushes vertices out along smooth, physical-scale macro normals scaled by:
          1. Normalized Poisson distance from all bone attachments (0 at every
             attachment, smoothly peaking at 1.0 at the medial belly between
             all attachments — works natively on fusiform, fan, triangular, and
             curved sheet muscles).
          2. Measured opposite-wall thickness (backcast along `-N_macro`) so
             each muscle scales proportionally to its true rest thickness.
          3. Physical-scale screened-Poisson macro normals (`N_macro` + medial
             core) so fine sculpted fiber striations move in parallel without
             normal-crossing spikes at 250%–800%+ and WITHOUT post-smoothing.
        """
        key = id(body)
        if key in self.hypertrophy:
            return self.hypertrophy[key]
        rest = np.asarray(body.rest_verts, dtype=np.float64)
        n_v = len(rest)
        faces = np.asarray(body.tris, dtype=np.int32).reshape(-1, 3)
        if n_v == 0 or len(faces) == 0:
            out = np.zeros((n_v, 3), dtype=np.float32)
            self.hypertrophy[key] = out
            return out
        # Passive connective-tissue sheets (fascia, aponeuroses, retinacula, tendon
        # sheaths) do not hypertrophy like contractile muscle bellies.
        b_name = str(getattr(body, "name", "")).lower()
        if any(tok in b_name for tok in ("fascia", "aponeurosis", "retinaculum", "ligament", "sheath", "tendon")):
            out = np.zeros((n_v, 3), dtype=np.float32)
            self.hypertrophy[key] = out
            return out

        # 1. Build undirected mesh adjacency and find connected components
        #    (e.g. multi-strip intercostal meshes contain ~11 separate bellies).
        raw_edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
        uniq_edges = np.unique(np.sort(raw_edges, axis=1), axis=0)
        e_a = np.concatenate((uniq_edges[:, 0], uniq_edges[:, 1]))
        e_b = np.concatenate((uniq_edges[:, 1], uniq_edges[:, 0]))
        deg = np.maximum(np.bincount(e_a, minlength=n_v).astype(np.float64), 1.0)
        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            adj = coo_matrix((np.ones(len(e_a), dtype=np.int8), (e_a, e_b)), shape=(n_v, n_v))
            n_comp, comp_ids = connected_components(adj, directed=False)
        except Exception:
            n_comp = 1
            comp_ids = np.zeros(n_v, dtype=np.int32)

        # 2. Compute raw rest face normals for signed-volume orientation checks,
        #    and derive smooth physical-scale macro normals per component so
        #    high-frequency fiber grooves never point opposing walls at each other.
        v0, v1, v2 = rest[faces[:, 0]], rest[faces[:, 1]], rest[faces[:, 2]]
        fn_rest = np.cross(v1 - v0, v2 - v0)

        skin_n = getattr(body, "_growth_skin_normals", None)
        skin_n64 = np.asarray(skin_n, dtype=np.float64) if (skin_n is not None and len(skin_n) == n_v) else None
        attachment = getattr(body, "attachment_weights", None)
        att64 = np.clip(np.asarray(attachment, dtype=np.float64), 0.0, 1.0) if (attachment is not None and len(attachment) == n_v) else None

        vn = np.zeros((n_v, 3), dtype=np.float64)
        comp_thickness = np.full(n_v, float(thickness), dtype=np.float64)
        comp_sheet = np.zeros(n_v, dtype=np.float64)
        comp_sigma = np.full(n_v, 0.012, dtype=np.float64)
        mobility = np.ones(n_v, dtype=np.float64)
        face_comp = comp_ids[faces[:, 0]]
        edge_comp = comp_ids[uniq_edges[:, 0]]
        comp_local_data = []

        for cid in range(n_comp):
            cmask = comp_ids == cid
            c_idx = np.flatnonzero(cmask)
            if len(c_idx) < 4:
                mobility[c_idx] = 0.0
                continue
            pts_c = rest[c_idx]
            ctr_c = pts_c.mean(axis=0)

            # Local vertex re-indexing for this component
            g2l = np.full(n_v, -1, dtype=np.int32)
            g2l[c_idx] = np.arange(len(c_idx), dtype=np.int32)
            fmask = face_comp == cid
            f_c = g2l[faces[fmask]] if np.any(fmask) else np.zeros((0, 3), dtype=np.int32)
            emask = edge_comp == cid
            e_c = g2l[uniq_edges[emask]] if np.any(emask) else np.zeros((0, 2), dtype=np.int32)

            # Per-component PCA gives true fiber axis, transverse width, and thickness
            rel_c = pts_c - ctr_c
            cov_c = (rel_c.T @ rel_c) / float(len(c_idx))
            evals, evecs = np.linalg.eigh(cov_c)
            s_thin = float(np.sqrt(max(float(evals[0]), 1e-10)))
            s_width = float(np.sqrt(max(float(evals[1]), 1e-10)))
            ax_c = evecs[:, 2]
            comp_thickness[c_idx] = max(1.65 * s_thin, 0.0025)
            aspect_c = s_thin / max(s_width, 1e-8)
            sheet_pca = float(np.clip((0.48 - aspect_c) / 0.30, 0.0, 1.0))
            comp_sheet[c_idx] = sheet_pca

            # Physical smoothing radius scaled to the component's transverse width
            sigma_macro = float(np.clip(0.55 * s_width, 0.006, 0.026))
            comp_sigma[c_idx] = sigma_macro
            comp_local_data.append((cid, c_idx, pts_c, e_c, s_width, sigma_macro))

            # Outward sign from rest signed volume (fixes inverted Z-Anatomy winding)
            out_sign = 1.0
            if np.any(fmask):
                signed_vol6 = float(np.sum(np.einsum("ij,ij->i", v0[fmask] - ctr_c, fn_rest[fmask])))
                if abs(signed_vol6) > 1e-12:
                    out_sign = -1.0 if signed_vol6 < 0.0 else 1.0
                else:
                    vn_raw = np.zeros((len(c_idx), 3), dtype=np.float64)
                    np.add.at(vn_raw, f_c[:, 0], fn_rest[fmask])
                    np.add.at(vn_raw, f_c[:, 1], fn_rest[fmask])
                    np.add.at(vn_raw, f_c[:, 2], fn_rest[fmask])
                    if float(np.sum(vn_raw * (pts_c - ctr_c))) < 0.0:
                        out_sign = -1.0

            # Smooth macro-surface proxy (never modifies `rest`!) -> smooth normals
            # free of micro fiber striations, tendon dimples, and facet noise.
            x_macro = self._screened_poisson_smooth(pts_c, e_c, pts_c, sigma_macro)
            vn_c = np.zeros((len(c_idx), 3), dtype=np.float64)
            if len(f_c):
                mv0, mv1, mv2 = x_macro[f_c[:, 0]], x_macro[f_c[:, 1]], x_macro[f_c[:, 2]]
                mfn = np.cross(mv1 - mv0, mv2 - mv0) * out_sign
                np.add.at(vn_c, f_c[:, 0], mfn)
                np.add.at(vn_c, f_c[:, 1], mfn)
                np.add.at(vn_c, f_c[:, 2], mfn)
            vn_len = np.linalg.norm(vn_c, axis=1, keepdims=True)
            # Fallback to rest normals for any degenerate collapsed vertices
            if np.any(vn_len[:, 0] <= 1e-10) and np.any(fmask):
                vn_r = np.zeros((len(c_idx), 3), dtype=np.float64)
                rfn = fn_rest[fmask] * out_sign
                np.add.at(vn_r, f_c[:, 0], rfn)
                np.add.at(vn_r, f_c[:, 1], rfn)
                np.add.at(vn_r, f_c[:, 2], rfn)
                vn_c = np.where(vn_len > 1e-10, vn_c, vn_r)
                vn_len = np.linalg.norm(vn_c, axis=1, keepdims=True)
            vn_c = np.where(vn_len > 1e-10, vn_c / np.maximum(vn_len, 1e-10), 0.0)

            # Smooth medial core (`X_medial`): guarantees divergent, non-crossing
            # outward directions even inside deep concave muscle creases/sulci
            # at extreme scales (500%–1000%+).
            sigma_med = float(np.clip(1.65 * s_width, 0.018, 0.075))
            x_med = self._screened_poisson_smooth(pts_c, e_c, pts_c, sigma_med)
            rad = x_macro - x_med
            rad_len = np.linalg.norm(rad, axis=1, keepdims=True)
            rad_valid = rad_len[:, 0] > max(s_thin * 0.08, 1e-4)
            rad_u = np.where(rad_valid[:, None], rad / np.maximum(rad_len, 1e-10), vn_c)
            # Blend smoothly toward radial-from-medial on fusiform bellies and
            # wherever macro-normal turns inward/concave relative to the core.
            dot_mr = np.einsum("ij,ij->i", vn_c, rad_u)
            concave_w = np.clip((0.35 - dot_mr) / 0.65, 0.0, 1.0)
            base_med_w = 0.25 * (1.0 - sheet_pca)
            w_rad = np.where(rad_valid, np.maximum(base_med_w, 0.70 * concave_w), 0.0)
            vn_c = (1.0 - w_rad[:, None]) * vn_c + w_rad[:, None] * rad_u
            # One physical-scale normal diffusion pass for C1-smooth flow across seams/rims
            vn_c = self._screened_poisson_smooth(pts_c, e_c, vn_c, sigma_macro * 0.65)
            vn_len = np.linalg.norm(vn_c, axis=1, keepdims=True)
            vn[c_idx] = np.where(vn_len > 1e-10, vn_c / np.maximum(vn_len, 1e-10), 0.0)

            # Normalized Poisson distance from attachments: 0 at every bone
            # attachment, smoothly peaking at 1.0 at the medial point between
            # all attachments. For split multi-part muscles (trapezius, deltoid,
            # pectoralis major), use the unified sibling solve so internal seams
            # never pinch.
            proj_c = rel_c @ ax_c
            span_c = max(float(np.ptp(proj_c)), 1e-8)
            u_c = (proj_c - proj_c.min()) / span_c
            anchor_c = np.zeros(len(c_idx), dtype=bool)
            if att64 is not None:
                att_c = att64[c_idx]
                anchor_c = att_c >= 0.72
            if not np.any(anchor_c & (u_c <= 0.14)):
                anchor_c |= u_c <= 0.05
            if not np.any(anchor_c & (u_c >= 0.86)):
                anchor_c |= u_c >= 0.95
            mobility[c_idx] = self._poisson_attachment_distance(pts_c, e_c, anchor_c)

        grp_key = _muscle_sibling_group(getattr(body, "name", ""))
        if grp_key is not None and len(self._sibling_groups.get(grp_key, [])) >= 2:
            uni_map = self._unified_sibling_mobility(grp_key)
            if id(body) in uni_map and len(uni_map[id(body)]) == n_v:
                mobility = uni_map[id(body)].copy()

        # 3. Superficial vs deep (bone-facing) weighting from macro normal vs skin normal:
        #    Sheet muscles keep their deep wall seated on bone; fusiform bellies
        #    inflate eccentrically outward away from the skeleton rather than
        #    pushing half their growth into the underlying bone.
        if skin_n64 is not None:
            facing = np.einsum("ij,ij->i", vn, skin_n64)
            superficial = np.clip((facing + 0.15) / 0.85, 0.0, 1.0)
        else:
            superficial = np.ones(n_v, dtype=np.float64)

        # 4. Measure true local wall-to-wall thickness by backcasting along smooth `-vn`
        #    into the muscle's rest BVH (perpendicular to the macro-surface, avoiding
        #    grazing diagonal chords on curved cups/sheets).
        local_full_thickness = self._measure_backcast_thickness(
            body, rest, vn, e_a, e_b, deg, comp_ids, n_comp, comp_thickness * 2.0
        )

        # Re-evaluate true sheet-ness from measured wall thickness vs BELLY-CORE
        # transverse width (excluding thin splayed finger/toe tendons, and using
        # the unified multi-part width for split sheets like 3-head deltoid,
        # 3-part trapezius, and 3-head pectoralis major!).
        sib_w = self._sibling_trans_width.get(grp_key, 0.0) if grp_key is not None else 0.0
        for cid, c_idx, pts_c, e_c, s_width, sigma_macro in comp_local_data:
            if len(c_idx) >= 6:
                th_c = local_full_thickness[c_idx]
                med_wall = float(np.median(th_c))
                core_m = th_c >= med_wall * 0.85
                core_pts = pts_c[core_m] if np.count_nonzero(core_m) >= 6 else pts_c
                rel_core = core_pts - core_pts.mean(axis=0)
                ev_core = np.linalg.eigvalsh((rel_core.T @ rel_core) / float(len(core_pts)))
                s_w_core = float(np.sqrt(max(float(ev_core[1]), 1e-10)))
                trans_width = max(3.0 * min(s_width, s_w_core), sib_w, 1e-4)
                wall_ratio = med_wall / trans_width
                sheet_measured = float(np.clip((0.24 - wall_ratio) / 0.14, 0.0, 1.0))
                comp_sheet[c_idx] = np.maximum(comp_sheet[c_idx], sheet_measured)

        # Fusiform bellies expand from both walls (0.5 * wall-to-wall thickness
        # per side); true sheet muscles keep the deep wall seated on bone and move
        # the superficial wall by the full wall-to-wall thickness.
        eff_thickness = local_full_thickness * (0.5 + 0.5 * comp_sheet)
        # Eccentric bone-clear weighting: keep the deep bone-facing wall seated
        # (0.12 on fusiform bellies, 0.0 on sheets) while the superficial belly
        # swells outward toward the skin.
        side_weight = (1.0 - comp_sheet) * (0.12 + 0.88 * superficial) + comp_sheet * superficial
        raw_amp = eff_thickness * side_weight * mobility

        # Diffuse the scalar amplitude field at physical cross-section scale so
        # backcast facet variation transitions smoothly (no hard clamping cliffs),
        # while keeping zero-mobility bone attachments strictly at 0.
        amp = raw_amp.copy()
        for cid, c_idx, pts_c, e_c, s_width, sigma_macro in comp_local_data:
            if len(c_idx) >= 4:
                base_c = self._screened_poisson_smooth(pts_c, e_c, (eff_thickness * side_weight)[c_idx], sigma_macro * 0.75)
                amp[c_idx] = np.maximum(base_c, 0.0) * mobility[c_idx]
        amp = np.maximum(amp, 0.0)

        # Eccentric outward direction bias away from bone on superficial fusiform walls
        dir_out = vn
        if skin_n64 is not None:
            ecc_w = (0.20 * (1.0 - comp_sheet) * superficial)[:, None]
            dir_out = vn + ecc_w * skin_n64
            d_len = np.linalg.norm(dir_out, axis=1, keepdims=True)
            dir_out = np.where(d_len > 1e-10, dir_out / np.maximum(d_len, 1e-10), vn)

        # Volume/area-consistent growth exponent per vertex:
        #   - Fusiform cylinders (sheet=0): area ~ r^2 => alpha = 0.62
        #   - Flat sheets (sheet=1): volume ~ thickness => alpha = 0.76
        # Keeps 150%-250% athletic/bodybuilder and 800% huge Hulk-scale without
        # 64x linear-diameter explosions that swallow elbows, wrists, and groin.
        alpha_v = (0.62 * (1.0 - comp_sheet) + 0.76 * comp_sheet).astype(np.float32)

        field = dir_out * amp[:, None]
        self.hypertrophy[key] = field.astype(np.float32)
        self.hypertrophy_alpha[key] = alpha_v
        return self.hypertrophy[key]

    def relax_growth(self, targets, iterations=3):
        """Quasistatic GPU contacts on coarse muscle samples; freeze the result.

        Each section has a smooth transverse displacement field, so collision
        corrections are redistributed coherently instead of moving isolated
        high-resolution vertices. No gravity or persistent velocity is used.
        """
        targets = [b for b in targets if b.muscle_scale > 1.0 and id(b) in self.hypertrophy]
        if not targets:
            return
        wp = self.wp
        colliders = [b for b in self.bodies if b.kind != "muscle" or b.muscle_scale > 1e-6]
        owner_index = {id(b): i for i,b in enumerate(colliders)}
        current_meshes = []
        for body in colliders:
            if body.kind != "muscle":
                current_meshes.append(self._rest_mesh(body))
                continue
            mesh = self.growth_meshes.get(id(body))
            if mesh is None:
                mesh = self._mesh(body.verts, body.tris)
                self.growth_meshes[id(body)] = mesh
            else:
                mesh.points.assign(body.verts)
                mesh.refit()
            current_meshes.append(mesh)
        rest_meshes = [self._rest_mesh(b) for b in colliders]
        ids = wp.array([m.id for m in current_meshes], dtype=wp.uint64, device=self.device)
        rest_ids = wp.array([m.id for m in rest_meshes], dtype=wp.uint64, device=self.device)
        bounds = np.array([(b.verts.min(0), b.verts.max(0)) for b in colliders])
        samples, originals, owners, offsets, neighbors = [], [], [], [0], []
        records = []
        cursor = 0
        for body in targets:
            rest = body.rest_verts
            cached = self.growth_controls.get(id(body))
            if cached is None:
                axis = np.asarray(body.fiber_axis, dtype=np.float32).copy()
                axis /= max(np.linalg.norm(axis), 1e-8)
                # Deterministic sampling in physical space, rather than
                # relying on irregular source triangle indexing.
                cell = max(.0015, float(np.ptp(rest, axis=0).max())/30.)
                _, sample = np.unique(np.floor((rest-rest.min(0))/cell).astype(np.int32), axis=0, return_index=True)
                if len(sample)>400:
                    sample = sample[np.linspace(0,len(sample)-1,400,dtype=int)]
                from spatial_grid import SpatialPointGrid
                grid = SpatialPointGrid(rest[sample])
                distance, nearest = grid.query(rest, k=min(8,len(sample)))
                distance = np.asarray(distance).reshape(len(rest),-1)
                nearest = np.asarray(nearest).reshape(len(rest),-1)
                weights = 1./np.maximum(distance, cell*.35)**2
                weights /= weights.sum(axis=1,keepdims=True)
                axial = rest@axis
                u = (axial-axial.min())/max(float(np.ptp(axial)),1e-8)
                mobility = np.clip(np.minimum(u,1-u)/.13,0,1)
                mobility = mobility**2*(3-2*mobility)
                attachment = getattr(body,"attachment_weights",None)
                if attachment is not None and len(attachment)==len(rest):
                    mobility *= np.clip((1-np.asarray(attachment))/.15,0,1)
                faces = np.asarray(body.tris,dtype=np.int32).reshape(-1,3)
                triangles = rest[faces]
                normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
                area = np.einsum("ij,ij->i",normal,normal)
                side = np.linalg.norm(triangles[:,1]-triangles[:,0],axis=1)*np.linalg.norm(triangles[:,2]-triangles[:,0],axis=1)
                valid = (area > 1e-18) & (np.sqrt(area) > .025*side)
                cached = (sample,nearest,weights.astype(np.float32),mobility.astype(np.float32),axis,faces,normal,area,valid)
                self.growth_controls[id(body)] = cached
            sample,nearest,weights,mobility,axis,faces,normal,area,valid = cached
            other = np.flatnonzero(np.all((bounds[:,0] <= body.verts.max(0)+.012) &
                                         (bounds[:,1] >= body.verts.min(0)-.012), axis=1))
            other = other[other != owner_index[id(body)]]
            neighbors.extend(other.tolist())
            offsets.append(len(neighbors))
            originals.append(rest[sample])
            samples.append(body.verts[sample])
            owners.extend([len(records)]*len(sample))
            records.append((body,sample,cursor,nearest,weights,mobility,axis,body.verts.copy(),faces,normal,area,valid))
            cursor += len(sample)
        if not neighbors:
            return
        if not hasattr(self,"growth_contact_kernel"):
            @wp.kernel
            def contact(points: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3),
                        owner: wp.array(dtype=int), offsets: wp.array(dtype=int), neighbors: wp.array(dtype=int),
                        ids: wp.array(dtype=wp.uint64), rest_ids: wp.array(dtype=wp.uint64),
                        output: wp.array(dtype=wp.vec3)):
                i = wp.tid()
                p = points[i]
                index = owner[i]
                best = float(0.)
                move = wp.vec3(0.)
                for j in range(offsets[index],offsets[index+1]):
                    collider = neighbors[j]
                    hit = wp.mesh_query_point_sign_normal(ids[collider],p,.025)
                    if hit.result and hit.sign < 0.0:
                        q = wp.mesh_eval_position(ids[collider],hit.face,hit.u,hit.v)
                        depth = wp.length(q-p)
                        baseline = float(.0005)
                        previous = wp.mesh_query_point_sign_normal(rest_ids[collider],rest[i],.025)
                        if previous.result and previous.sign < 0.0:
                            old = wp.mesh_eval_position(rest_ids[collider],previous.face,previous.u,previous.v)
                            baseline += wp.length(old-rest[i])
                        excess = depth-baseline
                        if excess > best:
                            best = excess
                            move = wp.normalize(q-p)*wp.min(.004,excess*.55)
                output[i] = move
            self.growth_contact_kernel = contact
        sample_wp = wp.array(np.concatenate(samples),dtype=wp.vec3,device=self.device)
        rest_wp = wp.array(np.concatenate(originals),dtype=wp.vec3,device=self.device)
        owner_wp = wp.array(owners,dtype=int,device=self.device)
        offsets_wp = wp.array(offsets,dtype=int,device=self.device)
        neighbors_wp = wp.array(neighbors,dtype=int,device=self.device)
        correction = wp.zeros(cursor,dtype=wp.vec3,device=self.device)
        for _ in range(iterations):
            wp.launch(self.growth_contact_kernel,dim=cursor,inputs=[sample_wp,rest_wp,owner_wp,offsets_wp,
                      neighbors_wp,ids,rest_ids,correction],device=self.device)
            moves = correction.numpy()
            for body,sample,start,nearest,weights,mobility,axis,target,faces,normal,area,valid in records:
                delta = np.sum(moves[start:start+len(sample)][nearest]*weights[:,:,None],axis=1)
                # Compliant shape matching maintains the requested cross-
                # section volume wherever the contact constraints permit it.
                delta += .12 * (target-body.verts)
                delta -= (delta@axis)[:,None]*axis
                delta *= mobility[:,None]
                # Validate contact relaxation through the shared geometry guard
                # (subdivide step fraction on failure, or roll back affected region).
                guard = self._guard(body)
                base_verts = body.verts.copy()

                def _propose_relax(a0: float, a1: float, cur_safe: np.ndarray) -> np.ndarray:
                    return (cur_safe + delta * (a1 - a0)).astype(np.float32)

                accepted_v, _ = guard.subdivide_step(
                    base_verts,
                    _propose_relax,
                    max_depth=3,
                    allow_region_rollback=True,
                    max_step_travel_ratio=0.04,
                    min_tri_area_ratio=0.02,
                )
                body.verts = accepted_v.astype(np.float32)
                mesh = current_meshes[owner_index[id(body)]]
                mesh.points.assign(body.verts)
                mesh.refit()
            sample_wp.assign(np.concatenate([body.verts[sample] for body,sample,*_ in records]))

    def grow(self, body, directions, belly, thickness, amount, *, absolute_target=None, global_apply=False):
        rest = body.rest_verts
        previous = body.verts.copy()
        old_scale = float(body.muscle_scale)
        if absolute_target is not None:
            target = float(np.clip(absolute_target, self.MIN_SCALE, 100.0))
        else:
            target = float(np.clip(old_scale + amount, self.MIN_SCALE, 100.0))
        if abs(target - 1.0) <= 1e-6:
            body.verts = rest.astype(np.float32).copy()
            body.muscle_scale = 1.0
            return body.verts - previous
        elif target < 1.0:
            collapse = self._atrophy_field(body)
            proposed_final = (rest + (1.0 - target) * collapse).astype(np.float32)
        else:
            resp = _hypertrophy_responsiveness(getattr(body, "name", ""), global_apply=global_apply)
            if resp <= 1e-6:
                body.verts = rest.astype(np.float32).copy()
                body.muscle_scale = target
                return body.verts - previous
            else:
                growth = self._hypertrophy_field(body, directions, belly, thickness)
                alpha_v = self.hypertrophy_alpha.get(id(body))
                if alpha_v is not None and len(alpha_v) == len(rest):
                    curve = (np.power(target, alpha_v.astype(np.float64)) - 1.0) * resp
                    proposed_final = (rest + growth * curve[:, None]).astype(np.float32)
                else:
                    curve = (float(target) ** 0.65 - 1.0) * resp
                    proposed_final = (rest + curve * growth).astype(np.float32)

        guard = self._guard(body)
        # Scale step/stretch limits with the user-requested scale delta so large
        # direct jumps (e.g. 100% -> 800%) are never shredded by partial vertex
        # rollbacks, while still rejecting non-finite coordinates and runaway blowups.
        scale_jump = max(abs(target - old_scale), 1.0)
        step_travel_lim = max(0.20, 0.35 * scale_jump)
        edge_stretch_lim = max(6.0, 4.0 * max(target, 1.0))
        accepted_v, report = guard.accept_or_rollback(
            proposed_final,
            previous,
            max_step_travel_ratio=step_travel_lim,
            max_edge_stretch=edge_stretch_lim,
            min_tri_area_ratio=-1e9,
            max_damp_iters=3,
            max_rollback_iters=3,
        )
        body.verts = accepted_v.astype(np.float32)
        body._last_guard_report = report
        # Store the requested thickness parameter, rather than deriving it
        # from collision-limited displacement. This makes undoing growth
        # deterministic even for muscles with heavily constrained surfaces.
        body.muscle_scale = target
        return body.verts - previous
