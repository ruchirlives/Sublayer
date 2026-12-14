"""Experimental surface approximations for MetaHuman lower-face sculpting."""
import numpy as np
from pxr import UsdSkel


def facial_regions(prim, count):
    """Group skin influences by joint name. Columns are cheek, jaw and chin."""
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
    groups = np.zeros((len(joints), 3), dtype=np.float32)
    for index, path in enumerate(joints):
        name = str(path).split('/')[-1].lower()
        if name.startswith('facial_'):
            for column, region in enumerate(('cheek', 'jaw', 'chin')):
                if region in name:
                    groups[index, column] = 1
                    break
    if not groups.any():
        return None
    return (groups[ids] * values[:, None]).reshape(count, width, 3).sum(axis=1)


def displacement(tool, regions, points, normals, hit, radius, strength, mask, backface):
    """Shape the dab using skin weights as soft boundaries, in world space."""
    distance = np.linalg.norm(points - hit, axis=1)
    nearest = int(distance.argmin())
    cheek, jaw, chin = regions.T
    if tool == 'muscle':
        # Concentrate the bulge over the dominant local influence.
        region = regions[:, regions[nearest].argmax()]
        weight = region ** 2
        direction = normals
        power = 2
    elif tool == 'fat':
        weight = np.sqrt(np.clip(cheek + 0.35 * (jaw + chin), 0, 1))
        direction = normals
        power = 1.5
    elif tool == 'bone':
        # Move the patch together to preserve its existing surface detail.
        weight = np.clip(jaw + chin, 0, 1)
        direction = normals[nearest]
        power = 1
    else:
        raise ValueError(f'Unknown anatomy brush {tool}')
    if weight[nearest] <= 0:
        return np.zeros_like(points)
    falloff = np.maximum(0, 1 - (distance / radius) ** 2) ** power
    amount = strength * radius * 0.08 * weight * falloff * np.clip(1 - mask, 0, 1)
    if backface is not None:
        amount[normals @ backface > 0.25] = 0
    return amount[:, None] * direction
