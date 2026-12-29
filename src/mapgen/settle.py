"""Nothing floats: every solid voxel must be joined, face to face, to the bottom
of the map.

Ace of Spades lets a piece of the world that is no longer joined to the ground
fall the moment a block near it is destroyed, so a floating roof, a stair left
hanging by a ruin or a leaf touching its tree only by a corner would come down
at the first shot. The last stage of the generator removes every such piece;
a piece of a building leaves a little rubble on the ground under it, as a
collapse would.
"""

import numpy as np

from . import voxels as V

PLANTS = V.PLANTS


def _grounded_scipy(solid):
    from scipy import ndimage
    lab, _ = ndimage.label(solid)                    # 6-connectivity
    roots = np.unique(lab[:, :, -1])
    roots = roots[roots > 0]
    keep = np.zeros(lab.max() + 1, bool)
    keep[roots] = True
    return keep[lab]


def _grounded_numpy(solid):
    """the same without scipy: cells standing on the bottom through a solid run,
    then spread across faces until nothing changes"""
    g = np.zeros_like(solid)
    g[:, :, -1] = solid[:, :, -1]
    for z in range(solid.shape[2] - 2, -1, -1):
        g[:, :, z] = solid[:, :, z] & g[:, :, z + 1]
    while True:
        n = g.copy()
        n[1:] |= g[:-1]
        n[:-1] |= g[1:]
        n[:, 1:] |= g[:, :-1]
        n[:, :-1] |= g[:, 1:]
        n[:, :, 1:] |= g[:, :, :-1]
        n[:, :, :-1] |= g[:, :, 1:]
        n &= solid
        if (n == g).all():
            return g
        g = n


def floating(mat):
    """boolean array of the solid voxels not joined to the bottom"""
    solid = mat > 0
    try:
        g = _grounded_scipy(solid)
    except ImportError:
        g = _grounded_numpy(solid)
    return solid & ~g


def settle(world, rng):
    """remove everything that floats; returns (voxels removed, of which not plants)"""
    f = floating(world.mat)
    total = int(f.sum())
    if not total:
        return 0, 0
    hard = f & ~np.isin(world.mat, PLANTS)
    cols = np.argwhere(hard.any(axis=2))
    world.mat[f] = V.AIR
    # rubble where a piece of a building came down
    for x, y in cols:
        if rng.random() < 0.5:
            z = int(np.argmax(world.mat[x, y] > 0))
            if 1 <= z < V.WATER_Z:
                world.mat[x, y, z - 1] = V.RUBBLE
    return total, int(hard.sum())
