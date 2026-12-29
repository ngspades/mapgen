"""Bridges and tunnels of the road network, and the underground of the world."""

import numpy as np

from . import voxels as V
from .roads import BRIDGE_FLAG, TUNNEL_FLAG

AIR = V.AIR


def _dirs(pts):
    d = np.gradient(pts, axis=0)
    n = np.hypot(d[:, 0], d[:, 1])[:, None]
    d = d / np.maximum(n, 1e-6)
    return d, np.stack([-d[:, 1], d[:, 0]], axis=1)


def _disk(S, px, py, rad):
    x0, x1 = int(max(0, np.floor(px - rad))), int(min(S, np.ceil(px + rad) + 1))
    y0, y1 = int(max(0, np.floor(py - rad))), int(min(S, np.ceil(py + rad) + 1))
    if x0 >= x1 or y0 >= y1:
        return None
    X = np.arange(x0, x1)[:, None]
    Y = np.arange(y0, y1)[None, :]
    d = np.hypot(X - px, Y - py)
    return x0, x1, y0, y1, d


def build_bridges(world, road, claim):
    S = world.size
    pts, r, fl, hw = road.pts, road.r, road.flags, road.hw
    d, nrm = _dirs(pts)
    idx = np.nonzero(fl == BRIDGE_FLAG)[0]
    if len(idx) == 0:
        return 0
    deck_mat = V.ASPHALT if road.kind == "highway" else V.WOOD
    side_mat = V.BRIDGE if road.kind == "highway" else V.WOOD_DARK
    # spans of consecutive samples
    spans = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    count = 0
    for sp in spans:
        if len(sp) < 4:
            continue
        count += 1
        for j, i in enumerate(sp):
            zs = int(V.WATER_Z - round(float(r[i])))
            px, py = pts[i]
            dk = _disk(S, px, py, hw + 1.0)
            if dk is None:
                continue
            x0, x1, y0, y1, dd = dk
            sub = world.mat[x0:x1, y0:y1]
            deck = dd <= hw + 0.4
            edge = deck & (dd > hw - 0.7)
            for dz, m in ((0, deck_mat), (1, side_mat), (2, side_mat)):
                z = zs + dz
                if 1 <= z < V.WATER_Z:
                    layer = sub[:, :, z]
                    layer[deck] = m
            # the deck's top is the road; clear the air above it (terrain that crept over)
            for dz in range(1, 6):
                z = zs - dz
                if z >= 1:
                    sub[:, :, z][deck] = AIR
            # a 2 high rail on both edges
            for dz in (1, 2):
                z = zs - dz
                if z >= 1:
                    layer = sub[:, :, z]
                    layer[edge] = V.RAIL if dz == 1 else V.METAL
            if road.kind == "highway":
                cl = dd <= 0.6
                if (i // 4) % 2 == 0:
                    sub[:, :, zs][cl] = V.ROAD_LINE
            c = claim[x0:x1, y0:y1]
            c[dd <= hw + 2.5] = np.maximum(c[dd <= hw + 2.5], 1)
        # pillars every ~9 cells, two per cross-section, down to whatever is solid
        for j in range(3, len(sp) - 3, 9):
            i = sp[j]
            zs = int(V.WATER_Z - round(float(r[i])))
            for off in (-hw + 0.8, hw - 0.8):
                px = pts[i, 0] + nrm[i, 0] * off
                py = pts[i, 1] + nrm[i, 1] * off
                for dx in (0, 1):
                    for dy in (0, 1):
                        X, Y = int(round(px)) + dx, int(round(py)) + dy
                        if not (0 <= X < S and 0 <= Y < S):
                            continue
                        col = world.mat[X, Y]
                        z = zs + 3
                        while z < V.WATER_Z and col[z] == AIR:
                            col[z] = V.CONCRETE
                            z += 1
        # abutments: nothing special, the graded embankment meets the first deck cell
    return count


def build_tunnels(world, road, claim):
    S = world.size
    pts, r, fl, hw = road.pts, road.r, road.flags, road.hw
    d, nrm = _dirs(pts)
    idx = np.nonzero(fl == TUNNEL_FLAG)[0]
    if len(idx) == 0:
        return 0
    spans = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    count = 0
    ra = hw + 1.3                 # half width of the opening
    rb = 4.6                      # its height
    for sp in spans:
        if len(sp) < 6:
            continue
        count += 1
        for j, i in enumerate(sp):
            zf = int(V.WATER_Z - round(float(r[i])))        # the road surface cell
            px, py = pts[i]
            dk = _disk(S, px, py, ra + 2.2)
            if dk is None:
                continue
            x0, x1, y0, y1, dd = dk
            X = np.arange(x0, x1)[:, None]
            Y = np.arange(y0, y1)[None, :]
            off = (X - px) * nrm[i, 0] + (Y - py) * nrm[i, 1]      # signed sideways distance
            sub = world.mat[x0:x1, y0:y1]
            ends = j < 2 or j >= len(sp) - 2
            for zz in range(zf - 8, zf + 1):
                dz = zf - zz                                   # height above the road surface (0 = surface)
                if dz == 0:
                    layer = sub[:, :, zz]
                    layer[np.abs(off) <= hw] = V.ASPHALT
                    if (i // 4) % 2 == 0:
                        layer[np.abs(off) <= 0.6] = V.ROAD_LINE
                    continue
                h = dz - 0.5
                inner = (off / ra) ** 2 + (h / rb) ** 2 <= 1.0
                outer = (off / (ra + 1.1)) ** 2 + (h / (rb + 1.1)) ** 2 <= 1.0
                layer = sub[:, :, zz]
                lining = outer & ~inner & (layer != AIR)
                layer[lining] = V.TILE if not ends else V.CONCRETE
                layer[inner] = AIR
            # a lamp every few cells on one side
            if j % 9 == 4:
                for k in range(1, 4):
                    xx, yy = int(round(px + nrm[i, 0] * (ra - 0.4))), int(round(py + nrm[i, 1] * (ra - 0.4)))
                    if 0 <= xx < S and 0 <= yy < S and 1 <= zf - k:
                        world.mat[xx, yy, zf - k] = V.METAL if k < 3 else V.LAMP
            c = claim[x0:x1, y0:y1]
            c[dd <= ra + 2.5] = np.maximum(c[dd <= ra + 2.5], 1)
    return count


def _carve_to_surface_ok(top, x, y, z, roof):
    return z >= top[x, y] + roof


def build_caves(world, rng, seed, top_elev, count, avoid=()):
    """winding cave passages through the mountains. Each one is a smooth 3D
    curve between two entrances on different slopes, with a radius that
    breathes, so there are no square corridors: chambers swell where it wanders.
    Returns the list of (start, end) entrance points."""
    S = world.size
    top = world.top()
    elev = V.WATER_Z - top.astype(np.int32)
    # entrances: mountain slopes (steep-ish, 14 to 34 blocks up)
    cand = np.argwhere((elev > 14) & (elev < 34))
    cand = cand[(cand[:, 0] > 30) & (cand[:, 0] < S - 30) & (cand[:, 1] > 30) & (cand[:, 1] < S - 30)]
    done = []
    if len(cand) < 100:
        return done
    tries = 0
    while len(done) < count and tries < count * 120:
        tries += 1
        a = cand[rng.integers(len(cand))]
        # a partner 50-130 blocks away, through rock (the mid point must be well above the passage)
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(55, 130) * (S / 512.0) ** 0.3
        b = np.array([a[0] + np.cos(ang) * dist, a[1] + np.sin(ang) * dist])
        bi = np.array([int(b[0]), int(b[1])])
        if not (20 < bi[0] < S - 20 and 20 < bi[1] < S - 20):
            continue
        if not (12 < elev[bi[0], bi[1]] < 36):
            continue
        mid = (a + bi) // 2
        if elev[mid[0], mid[1]] < 16:
            continue
        if any(np.hypot(a[0] - p[0][0], a[1] - p[0][1]) < 50 for p in done):
            continue
        if any(np.hypot(q[0] - sx, q[1] - sy) < sr for q in (a, bi, mid) for sx, sy, sr in avoid):
            continue
        _carve_passage(world, a, bi, top, elev, rng, seed + len(done))
        done.append((tuple(a), tuple(bi)))
    return done


def _carve_passage(world, a, b, top, elev, rng, seed):
    S = world.size
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    # passage depth: it enters at the surface z of its end points, dives to
    # 12 blocks under the mid slope and rises again
    za = int(top[int(ax), int(ay)])
    zb = int(top[int(bx), int(by)])
    L = int(np.hypot(bx - ax, by - ay))
    N = max(40, int(L * 1.4))
    t = np.linspace(0, 1, N)
    # wander sideways with two slow sines + noise
    perp = np.array([-(by - ay), bx - ax]) / max(L, 1)
    ph1, ph2 = rng.uniform(0, 6.28, 2)
    off = 9.0 * np.sin(t * np.pi * 2.0 + ph1) + 4.0 * np.sin(t * np.pi * 5.0 + ph2)
    off *= np.sin(np.pi * t) ** 0.7
    xs = ax + (bx - ax) * t + perp[0] * off
    ys = ay + (by - ay) * t + perp[1] * off
    base_z = (za + (zb - za) * t)
    surf = np.array([top[int(np.clip(x, 0, S - 1)), int(np.clip(y, 0, S - 1))] for x, y in zip(xs, ys)], np.float64)
    dive = 11.0 * np.sin(np.pi * t) ** 0.8
    zc = np.minimum(base_z + dive + 3.2 * np.sin(t * 17.0 + seed), V.WATER_Z - 5.0)
    zc = np.maximum(zc, np.minimum(surf + 4.2, V.WATER_Z - 5.0))   # stay under the surface except at the mouths
    zc = np.where((t < 0.04) | (t > 0.96), surf + 2.0, zc)
    rad = 2.6 + 1.1 * np.sin(t * 23.0 + ph1) + 1.0 * np.sin(t * 7.0 + ph2)
    chamber = (np.sin(t * 9.0 + ph2) > 0.9)
    rad = np.where(chamber, rad + 3.5, rad)
    rad = np.clip(rad, 2.2, 7.0)
    for i in range(N):
        x, y, z, r = xs[i], ys[i], zc[i], rad[i]
        mouth = i < N * 0.06 or i > N * 0.94
        world.carve_ball(x, y, z, r, min_roof=0 if mouth else 2, top=None, rz=r * 0.78)
    # moss and darker stone on the inside: recolour the cave walls lightly
    for i in range(0, N, 3):
        x, y, z, r = int(xs[i]), int(ys[i]), int(zc[i]), rad[i]
        for k in range(3):
            xx = x + int(rng_off(i, k, 0) * (r + 1))
            yy = y + int(rng_off(i, k, 1) * (r + 1))
            zz = z + int(rng_off(i, k, 2) * (r + 1) * 0.8)
            if 0 <= xx < S and 0 <= yy < S and 1 <= zz < V.WATER_Z - 1 and world.mat[xx, yy, zz] in (V.ROCK, V.DIRT):
                world.mat[xx, yy, zz] = V.CAVE_MOSS if (i + k) % 5 == 0 else V.CAVE_ROCK


def rng_off(i, k, a):
    v = np.sin(i * 12.9898 + k * 78.233 + a * 37.719) * 43758.5453
    return (v - np.floor(v)) * 2 - 1
