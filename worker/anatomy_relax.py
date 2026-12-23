"""Topology-aware relaxation of fitted muscle surfaces and template contacts."""
from __future__ import annotations

import sys
import numpy as np

from anatomy_fit import _warp_runtime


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
