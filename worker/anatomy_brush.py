"""Experimental surface approximations for MetaHuman lower-face sculpting."""
from dataclasses import dataclass

import numpy as np
from pxr import UsdSkel


def _skin_weights(prim, count):
    """Resolve the mesh-local joint order before indexing skin weights."""
    if not prim or not prim.HasAPI(UsdSkel.BindingAPI):
        return None
    binding = UsdSkel.BindingAPI(prim)
    joints = binding.GetJointsAttr().Get()
    if not joints:
        skeleton = binding.GetInheritedSkeleton()
        if not skeleton:
            return None
        joints = skeleton.GetJointsAttr().Get()
    indices = binding.GetJointIndicesPrimvar()
    weights = binding.GetJointWeightsPrimvar()
    if not joints or not indices or not weights:
        return None
    width = indices.GetElementSize()
    ids = np.asarray(indices.ComputeFlattened())
    values = np.asarray(weights.ComputeFlattened(), dtype=np.float32)
    if (width <= 0 or ids.shape != (count * width,) or ids.shape != values.shape
            or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(joints))
            or not np.isfinite(values).all()):
        return None
    return joints, ids.reshape(count, width), values.reshape(count, width)


@dataclass
class FaceAtlas:
    rest: np.ndarray
    normals: np.ndarray
    regions: np.ndarray
    compartments: np.ndarray
    axes: np.ndarray
    depth: np.ndarray


def build_atlas(prim, rest, normals):
    skin = _skin_weights(prim, len(rest))
    if skin is None:
        return None
    return fit_atlas(rest, normals, *skin)


def fit_atlas(rest, normals, joints, ids, values):
    """Fit an artist-oriented proxy atlas once per mesh and active layer.

    Each facial influence is a soft compartment. Its longest spatial axis
    approximates fibre flow. These are rig-derived estimates, not measurements.
    """
    regions = np.zeros((len(rest), 3), dtype=np.float32)
    compartments = []
    axes = []
    for index, path in enumerate(joints):
        name = str(path).split('/')[-1].lower()
        if not name.startswith('facial_'):
            continue
        column = next((i for i, key in enumerate(('cheek', 'jaw', 'chin')) if key in name), None)
        if column is None:
            continue
        weights = np.where(ids == index, values, 0).sum(axis=1)
        active = weights > 0
        if not active.any():
            continue
        regions[:, column] += weights
        compartments.append(weights)
        local = rest[active]
        mass = weights[active]
        centred = local - np.average(local, axis=0, weights=mass)
        covariance = (centred.T * mass) @ centred
        eigenvalues, vectors = np.linalg.eigh(covariance)
        # Round or point-like regions have no reliable preferred direction.
        axis = vectors[:, -1] if eigenvalues[-1] > 1.1 * eigenvalues[-2] else np.zeros(3)
        axes.append(axis)
    if not compartments:
        return None
    # A scale-relative inner envelope limits repeated inward tissue edits.
    span = np.linalg.norm(np.ptp(rest[regions.sum(axis=1) > 0], axis=0))
    depth = span * (0.025 + 0.055 * regions[:, 0])
    return FaceAtlas(rest.copy(), normals.copy(), regions, np.column_stack(compartments),
                     np.asarray(axes, dtype=np.float32), depth)


def displacement(tool, atlas, points, normals, hit, radius, strength, mask, backface):
    offsets = points - hit
    distance2 = np.einsum('ij,ij->i', offsets, offsets)
    nearest = int(distance2.argmin())
    influences = atlas.compartments[nearest]
    dominant = int(influences.argmax())
    if influences[dominant] <= 0:
        return np.zeros_like(points)
    cheek, jaw, chin = atlas.regions.T
    direction = normals
    if tool == 'muscle':
        axis = atlas.axes[dominant]
        normal = atlas.normals[nearest]
        tangent = axis - normal * np.dot(axis, normal)
        length = np.linalg.norm(tangent)
        if length > 0.1:
            along = np.einsum('ij,j->i', offsets, tangent / length)
            across2 = np.maximum(0, distance2 - along ** 2)
            distance2 = distance2 + 2 * across2
        weight = atlas.compartments[:, dominant] ** 2
        power = 2
    elif tool == 'fat':
        # Overlapping influences blend at boundaries. Disjoint pads stay isolated.
        overlap = np.minimum(atlas.compartments, influences).sum(axis=1)
        weight = overlap * np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0, 1))
        power = 1.5
    elif tool == 'bone':
        weight = np.clip(jaw + chin, 0, 1)
        direction = atlas.normals[nearest]
        power = 1
    else:
        raise ValueError(f'Unknown anatomy brush {tool}')
    if weight[nearest] <= 0:
        return np.zeros_like(points)
    falloff = np.maximum(0, 1 - distance2 / radius ** 2) ** power
    amount = strength * radius * 0.08 * weight * falloff * np.clip(1 - mask, 0, 1)
    if backface is not None:
        amount[normals @ backface > 0.25] = 0
    delta = amount[:, None] * direction
    if strength < 0:
        limit = atlas.depth * (2 if tool == 'bone' else 1)
        offset = np.einsum('ij,ij->i', points - atlas.rest, atlas.normals)
        inward = -np.einsum('ij,ij->i', delta, atlas.normals)
        moving = inward > 0
        scale = np.clip((limit[moving] + offset[moving]) / inward[moving], 0, 1)
        delta[moving] *= scale[:, None]
    return delta
