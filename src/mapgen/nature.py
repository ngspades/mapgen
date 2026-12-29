"""Vegetation, boulders and ground cover, placed by biome."""

import numpy as np

from . import structures as ST
from . import terrain as T
from . import voxels as V
from .noise import fbm, grid


def plant(ctx, gen):
    w = ctx.w
    rng = ctx.rng
    S = ctx.S
    seed = ctx.seed
    biome = gen.biome
    # the ground under the plants already there: a crown overhanging a street is
    # not ground, and a tree planted on it would float
    solid = w.mat > 0
    for m in V.PLANTS + (V.LAMP, V.METAL):
        solid &= w.mat != m
    top = np.argmax(solid, axis=2).astype(np.int16)
    del solid
    claim = ctx.claim
    slope = gen.slope
    # a crown reaches up to 8 blocks from its trunk (a branch and its clump of
    # leaves): keep trunks that far from any road, and 6 from a town, a village,
    # a base or any building, so no crown hangs over a street or a roof
    def grow(m, n):
        for _ in range(n):
            g = m.copy()
            g[1:] |= m[:-1]
            g[:-1] |= m[1:]
            g[:, 1:] |= m[:, :-1]
            g[:, :-1] |= m[:, 1:]
            m = g
        return m
    near_road = grow(claim == 1, 8) | grow(claim >= 2, 6)
    # a density noise per biome so woods come in clumps with clearings
    X, Y = grid(S)
    clump = fbm(X / 28.0, Y / 28.0, seed + 400, 3)
    dens = np.zeros((9,) + biome.shape, np.float32)
    dens[T.FOREST] = 0.34 * (0.15 + clump * 1.6)
    dens[T.TAIGA] = 0.30 * (0.15 + clump * 1.5)
    dens[T.PLAINS] = 0.045 * (0.2 + clump * 1.8)
    dens[T.SAVANNA] = 0.03 * (0.2 + clump * 1.8)
    dens[T.DESERT] = 0.022 * clump
    dens[T.SWAMP] = 0.12 * (0.3 + clump)
    dens[T.BEACH] = 0.012
    dens[T.ROCK] = 0.0
    dens[T.SNOW] = 0.0
    th = gen.theme
    for k, mul in th.density.items():
        dens[k] *= mul
    table = {k: ([n for n, _ in v], np.array([p for _, p in v]) / sum(p for _, p in v)) for k, v in th.trees.items()}
    cell = 3
    placed = 0
    for cx in range(2, S - 2, cell):
        for cy in range(2, S - 2, cell):
            x = cx + int(rng.integers(0, cell))
            y = cy + int(rng.integers(0, cell))
            if not (2 <= x < S - 2 and 2 <= y < S - 2):
                continue
            z = int(top[x, y])
            e = V.WATER_Z - z
            if e < 1 or e > th.tree_line or slope[x, y] > 2.0:
                continue
            c = claim[x, y]
            m = w.mat[x, y, z]
            if c == 1 or c == 3 or m in (V.ASPHALT, V.SIDEWALK, V.CONCRETE, V.TILE, V.GRAVEL, V.ROAD_LINE, V.WOOD, V.BRICK,
                                         V.ROCK, V.SNOW, V.FARM, V.FARM2, V.PLASTER, V.RUBBLE, V.WHEAT, V.CORN, V.VINE, V.PADDY,
                                         V.COBBLE, V.PACKED_DIRT, V.SANDSTONE, V.GRANITE, V.GRANITE_DARK, V.SOAPSTONE,
                                         V.STONE, V.WHITE, V.SANDSTONE_DARK):
                if not (m == V.ROCK and biome[x, y] == T.ROCK):
                    continue
            b = int(biome[x, y])
            p = dens[b, x, y] * (cell * cell) / 9.0
            if c == 2 or near_road[x, y]:
                continue           # no wild tree in a town or a village, nor over a road
            if rng.random() > p:
                continue
            if b in table:
                kind = rng.choice(table[b][0], p=table[b][1])
            elif b == T.FOREST:
                kind = rng.choice(["oak", "oak", "oak", "pine", "autumn", "bush"], p=[.3, .2, .15, .17, .08, .10])
            elif b == T.TAIGA:
                kind = rng.choice(["pine", "pine", "pine", "bush", "dead"], p=[.4, .3, .2, .06, .04])
            elif b == T.PLAINS:
                kind = rng.choice(["oak", "bush", "autumn"], p=[.5, .4, .1])
            elif b == T.SAVANNA:
                kind = rng.choice(["oak", "bush", "dead"], p=[.4, .5, .1])
            elif b == T.DESERT:
                kind = rng.choice(["cactus", "dead", "bush"], p=[.7, .1, .2])
            elif b == T.SWAMP:
                kind = rng.choice(["dead", "reed", "oak", "bush"], p=[.25, .45, .2, .1])
            elif b == T.BEACH:
                kind = "palm"
            else:
                continue
            ST.tree(ctx, x, y, z, str(kind), rng)
            placed += 1
    # reeds on the shore, boulders on slopes and in the desert
    boulders = 0
    for _ in range(int(S * S / 900)):
        x, y = int(rng.integers(4, S - 4)), int(rng.integers(4, S - 4))
        z = int(top[x, y])
        e = V.WATER_Z - z
        b = int(biome[x, y])
        if e < 2 or claim[x, y] in (1, 3):
            continue
        if b in (T.ROCK, T.DESERT, T.SNOW) or slope[x, y] > 1.0:
            r = rng.uniform(1.3, 3.2)
            mat = V.ROCK_DARK if rng.random() < 0.5 else V.ROCK
            w.ball(x, y, z, r, mat, ry=r * rng.uniform(0.8, 1.3), rz=r * 0.7)
            boulders += 1
    return placed, boulders
