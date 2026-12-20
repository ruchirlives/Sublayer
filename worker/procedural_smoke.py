"""Generate deterministic sparse density grids in an isolated OpenVDB runtime."""
import json
import math
import sys

import numpy as np


def silk_density(config, x, y, z, voxel, size, transverse):
    """Rasterize thin, folded ribbons and their internal flowing striations."""
    field = np.zeros((len(x), len(y), len(z)), dtype=np.float32)
    h = np.clip(y + .5, 0, 1)
    phase = config['phase'] % (2 * math.pi)
    secondary = config.get('secondary', False)
    rng = np.random.default_rng(config['seed'] + (173 if secondary else 0))
    turbulence = config['turbulence']
    count = config['count']
    width = config['ribbonWidth'] * (.75 if secondary else 1.0)
    thickness = config['thickness'] * .32
    min_thickness = .65 * voxel / min(size[0], size[transverse])
    for index in range(count):
        offset = index * 2 * math.pi / count + rng.uniform(-.3, .3) + (1.1 if secondary else 0)
        start = rng.uniform(0, .12)
        end = rng.uniform(.88, 1.0)
        t = np.clip((h - start) / (end - start), 0, 1)
        envelope = np.maximum(0, np.sin(np.pi * t))
        angle = offset + phase + 2 * math.pi * config['swirl'] * t
        angle += .38 * np.sin(7 * t + offset) + .18 * turbulence * np.sin(19 * t - offset)
        radius = .29 + .08 * np.sin(8 * t + offset) + .025 * turbulence * np.sin(23 * t + offset)
        cx = radius * np.cos(angle) + .045 * np.sin(11 * t + offset)
        cz = radius * np.sin(angle) + .035 * np.cos(13 * t + offset)
        orientation = angle + np.pi * .5 + config['twist'] * 2 * math.pi * t
        orientation += .45 * np.sin(9 * t + offset) + .25 * turbulence * np.sin(24 * t - offset)
        half_width = width * envelope ** .7 * (.72 + .28 * np.sin(12 * t + offset))
        for j in np.flatnonzero(envelope > .015):
            w = max(float(half_width[j]), min_thickness)
            sigma = max(thickness * (.65 + .35 * envelope[j]), min_thickness)
            reach = (2.4 if secondary else 1.65) * w + (9 if secondary else 4) * sigma
            i0, i1 = np.searchsorted(x, [cx[j] - reach, cx[j] + reach])
            k0, k1 = np.searchsorted(z, [cz[j] - reach, cz[j] + reach])
            dx = x[i0:i1, None] - cx[j]
            dz = z[None, k0:k1] - cz[j]
            a = orientation[j]
            u = (dx * np.cos(a) + dz * np.sin(a)) / w
            v = -dx * np.sin(a) + dz * np.cos(a)
            # Corrugation of the sheet creates folds and changes its apparent
            # thickness along a ray. Fine coherent modulation keeps the folds
            # flowing with the spine instead of introducing isolated speckles.
            fold = w * (.23 * np.sin(3.5 * u + 14 * t[j] + offset) + .09 * turbulence * np.sin(10 * u - 21 * t[j]))
            fold += w * .035 * turbulence * np.sin(23 * u + 39 * t[j])
            feather = np.clip((1 - abs(u)) / config['feather'], 0, 1)
            feather = feather * feather * (3 - 2 * feather)
            sheet = np.exp(-.5 * ((v - fold) / sigma) ** 2) * feather
            # Narrow ridges inside the sheet, brighter folded rims, and
            # branch filaments that separate from the translucent body.
            strand_phase = 2 * math.pi * (config['filaments'] + 3) * (u + .075 * np.sin(11 * t[j] + 3 * u + offset) + .025 * np.sin(24 * t[j] - 9 * u))
            threads = np.maximum(0, np.cos(strand_phase)) ** 8
            microthreads = np.maximum(0, np.cos(strand_phase * 2.37 + 1.2 * np.sin(13 * t[j] + 4 * u))) ** 14
            rim = np.exp(-((abs(u) - .79) / .065) ** 2)
            fine = .65 + .35 * np.sin(11 * u + 31 * t[j] + offset) * np.cos(27 * u - 19 * t[j])
            detail = .11 + .36 * threads * fine + .12 * microthreads * fine + .58 * rim
            if secondary:
                detail = .075 + .38 * threads * fine + .09 * microthreads + .19 * rim
            strength = envelope[j] ** .85 * min(1.0, thickness / sigma)
            patch = sheet * detail
            if secondary:
                # Turquoise wisps have a diffuse halo surrounding their fine
                # folded strands, while the gold ribbons keep a crisp core.
                halo = np.exp(-.5 * ((v - fold) / (sigma * 2.8)) ** 2) * feather
                patch += halo * (.035 + .025 * fine)
            field[i0:i1, j, k0:k1] += patch * strength
            for strand in range(config['filaments']):
                side = -1 if strand % 2 else 1
                spacing = (strand // 2 + 1) * (.28 if secondary else .13)
                branch_t = np.clip((t[j] - (.12 + .055 * strand)) / .72, 0, 1)
                branch_envelope = np.sin(np.pi * branch_t)
                branch_u = side * (.72 + spacing * branch_envelope + .14 * np.sin(branch_t * 9 + strand))
                branch_fold = w * (.23 * np.sin(3.5 * branch_u + 14 * t[j] + offset) + .09 * turbulence * np.sin(10 * branch_u - 21 * t[j]))
                branch_fold += side * w * (.48 if secondary else .24) * branch_envelope * np.sin(branch_t * 7 + strand)
                strand_sigma = max(min_thickness, sigma * .6)
                distance = ((u - branch_u) * w / strand_sigma) ** 2 + ((v - branch_fold) / strand_sigma) ** 2
                field[i0:i1, j, k0:k1] += np.exp(-.5 * distance) * strength * .22 * branch_envelope
    return field


def density_field(config):
    n = config['resolution']
    size = np.asarray(config['size'], dtype=float)
    voxel = max(size) / n
    shape = np.maximum(4, np.ceil(size / voxel).astype(int))
    axes = [(np.arange(length, dtype=np.float32) + .5 - length * .5) * voxel / dim
            for length, dim in zip(shape, size)]
    vertical = 2 if config['up'] == 'Z' else 1
    transverse = 1 if vertical == 2 else 2
    x, y, z = axes[0], axes[vertical], axes[transverse]
    phase = config['phase'] % (2 * math.pi)
    rng = np.random.default_rng(config['seed'])
    field = None if config['mode'] == 'silk' else np.zeros((len(x), len(y), len(z)), dtype=np.float32)
    height = np.clip(y + .5, 0, 1)
    if config['mode'] == 'wisps':
        height = np.clip(height * 2.2, 0, 1)
    turbulence = config['turbulence']
    thickness = config['thickness']
    filaments = config['filaments']
    minimum_width = .72 * voxel / min(size[0], size[transverse])

    if config['mode'] == 'silk':
        field = silk_density(config, x, y, z, voxel, size, transverse)
    else:
        # Each tendril has a continuously curling spine. Smaller strands peel away
        # from it at different heights, with independently tapered ends and curls.
        for index in range(config['count']):
            offset = index * 2 * math.pi / config['count'] + rng.uniform(-.35, .35)
            for strand in range(filaments + 1):
                main = strand == 0
                begin = 0.0 if main else rng.uniform(.04, .48)
                end = 1.0 if main else rng.uniform(max(begin + .22, .58), 1.0)
                progress = np.clip((height - begin) / (end - begin), 0, 1)
                envelope = np.maximum(0, np.sin(np.pi * progress))
                separation = np.sin(np.pi * progress * .8) ** 1.2
                side = rng.choice([-1., 1.])
                curl = rng.uniform(.5, 1.5)
                drift = rng.uniform(.14, .34) * side if not main else 0.0
                angle = offset + config['swirl'] * 2 * math.pi * height + phase
                angle += turbulence * (.26 * np.sin(height * 13 + offset) + .14 * np.sin(height * 29 - offset))
                angle += drift * 2 * math.pi * separation + (0.0 if main else .26 * np.sin(progress * 11 * curl) * separation)
                radius = .33 + turbulence * (.055 * np.sin(height * 9 + offset) + .018 * np.sin(height * 37 - offset))
                radius += (0.0 if main else side * .07 * separation + .035 * np.sin(progress * 15 * curl) * separation)
                cx = radius * np.cos(angle) + .018 * turbulence * np.sin(height * 41 + offset)
                cz = radius * np.sin(angle) + .018 * turbulence * np.cos(height * 37 - offset)
                width_scale = .63 if main else rng.uniform(.22, .46)
                width = thickness * width_scale * np.maximum(.12, envelope ** .7)
                width *= 1 + .22 * turbulence * np.sin(height * 47 + offset + strand)
                strength = 1.25 if main else rng.uniform(.38, .72)

                # Stamp only the thin region surrounding each centerline. Higher
                # resolutions retain fine branches without allocating a full
                # temporary 3D array per strand.
                for j in np.flatnonzero(envelope > .01):
                    w = max(float(width[j]), minimum_width)
                    reach = 4.5 * w
                    i0, i1 = np.searchsorted(x, [cx[j] - reach, cx[j] + reach])
                    k0, k1 = np.searchsorted(z, [cz[j] - reach, cz[j] + reach])
                    dx = x[i0:i1, None] - cx[j]
                    dz = z[None, k0:k1] - cz[j]
                    a = angle[j]
                    radial = dx * np.cos(a) + dz * np.sin(a)
                    tangent = -dx * np.sin(a) + dz * np.cos(a)
                    # Two spatial frequencies distort the filament edge and
                    # create denser knots separated by transparent wisps.
                    noise = np.sin(115 * dx + 92 * dz + height[j] * 73 + offset)
                    fine = np.sin(221 * dx - 173 * dz + height[j] * 139 + strand)
                    radial += turbulence * w * (.28 * noise + .13 * fine)
                    distance = (radial / w) ** 2 + (tangent / (w * 1.5)) ** 2
                    opacity = strength * min(1.0, float(width[j]) / w) * envelope[j] ** .8 * (1 - .28 * turbulence + .22 * turbulence * noise + .06 * turbulence * fine)
                    field[i0:i1, j, k0:k1] += np.exp(-.5 * distance) * opacity
    # Fade the density at the box boundary to avoid visible clipping.
    for dimension, axis in enumerate((x, y, z)):
        edge = np.clip((.5 - abs(axis)) * 12, 0, 1) ** 2
        reshape = [1, 1, 1]
        reshape[dimension] = len(axis)
        field *= edge.reshape(reshape)
    field[field < .003] = 0
    if vertical == 2:
        field = np.ascontiguousarray(field.transpose(0, 2, 1))
    origin = tuple((.5 - shape * .5) * voxel)
    return field, float(voxel), origin


def write_grid(config, destination):
    import openvdb as vdb
    density, voxel, origin = density_field(config)
    grid = vdb.FloatGrid()
    grid.name = 'density'
    grid.gridClass = vdb.GridClass.FOG_VOLUME
    grid.transform = vdb.createLinearTransform(voxelSize=voxel)
    grid.transform.postTranslate(origin)
    grid.copyFromArray(density, tolerance=.003)
    vdb.write(destination, grids=[grid])


if __name__ == '__main__':
    write_grid(json.load(sys.stdin), sys.argv[1])
