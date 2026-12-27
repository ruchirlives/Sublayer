"""Rest-mesh correspondence and posed displacement reflection for Cache Sculptor."""
import numpy as np

from spatial_grid import SpatialPointGrid


def mirror_pairs(rest):
    """Find mutual counterparts across the mesh-local X=0 plane."""
    rest = np.asarray(rest, dtype=np.float64)
    reflected = rest.copy()
    reflected[:, 0] *= -1
    try:
        from scipy.spatial import cKDTree
        dist1, pairs = cKDTree(rest).query(reflected, k=1, workers=-1)
        dist1 = np.asarray(dist1, dtype=np.float64)
        pairs = np.asarray(pairs, dtype=np.int64)
    except Exception:
        distance, candidates = SpatialPointGrid(rest).query(reflected)
        dist1 = distance[:, 0]
        pairs = candidates[:, 0]
    indices = np.arange(len(rest))
    tolerance = max(1e-7, np.linalg.norm(np.ptp(rest, axis=0)) * .01)
    mutual = (pairs[pairs] == indices) & (dist1 <= tolerance)
    opposite = rest[:, 0] * rest[pairs, 0] <= 0
    seam = (pairs == indices) & (np.abs(rest[:, 0]) <= tolerance * .1)
    return np.where(mutual & (opposite | seam), pairs, -1)


def mirror_delta(delta, pairs, frames=None, inverse=None, mask=None):
    """Reflect the stronger edit in each pair and preserve centreline vertices."""
    valid = np.flatnonzero(pairs >= 0)
    partners = pairs[valid]
    if delta.ndim == 1:
        result = delta.copy()
        incoming = delta[partners]
        result[valid] = np.where(np.abs(incoming) > np.abs(delta[valid]), incoming, delta[valid])
        return result
    rest = np.einsum('ni,nij->nj', delta, inverse)
    reflected = rest[partners].copy()
    reflected[:, 0] *= -1
    stronger = np.linalg.norm(reflected, axis=1) > np.linalg.norm(rest[valid], axis=1)
    target = valid[stronger]
    result = delta.copy()
    result[target] = np.einsum('ni,nij->nj', reflected[stronger], frames[target])
    result[target] *= (1 - mask[target, None])
    seam = valid[valid == partners]
    result[seam] -= rest[seam, :1] * frames[seam, 0, :]
    return result
