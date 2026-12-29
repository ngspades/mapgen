"""Gameplay checks on a finished world: can a player get from one place to the
others on foot (one block steps), and how much of the map is open ground."""

from collections import deque

import numpy as np

from . import voxels as V

LEAVES = V.LEAVES + (V.LAMP,)


def walk_surface(world):
    """z of the highest cell a player can stand on in every column (leaves and
    lamps do not count: you walk under a tree)"""
    solid = (world.mat > 0)
    for m in LEAVES:
        solid &= world.mat != m
    top = np.argmax(solid, axis=2)
    return top


def reach(world, start, step=1, swim=True, top=None):
    """boolean map of the columns reachable from `start` (x, y), moving between
    4-neighbours whose surface differs by at most `step` blocks (a drop of up
    to 3 is fine). Water columns are crossed only when swim is True."""
    S = world.size
    top = walk_surface(world) if top is None else top
    water = top >= V.WATER_Z
    seen = np.zeros((S, S), bool)
    q = deque()
    sx, sy = start
    seen[sx, sy] = True
    q.append((sx, sy))
    tl = top.tolist()
    wl = water.tolist()
    seen_l = seen.tolist()
    while q:
        x, y = q.popleft()
        z = tl[x][y]
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < S and 0 <= ny < S and not seen_l[nx][ny]:
                if wl[nx][ny] and not swim:
                    continue
                dz = z - tl[nx][ny]        # positive = the neighbour is lower
                if wl[nx][ny] or wl[x][y]:
                    ok = True
                else:
                    ok = -step <= dz <= 3
                if ok:
                    seen_l[nx][ny] = True
                    q.append((nx, ny))
    return np.array(seen_l, bool)


def report(world, sites):
    """reachability of every site from the first base, on foot and swimming"""
    top = walk_surface(world)
    bases = [s for s in sites if s.kind.startswith("base")]
    out = {}
    if not bases:
        return out
    a = bases[0]
    S = world.size
    for swim in (False, True):
        r = reach(world, (a.x, a.y + 15), step=1, swim=swim, top=top)

        def near(s, rad=16):
            return bool(r[max(0, s.x - rad):min(S, s.x + rad + 1), max(0, s.y - rad):min(S, s.y + rad + 1)].any())
        # the colosseum is not here: its stands are a wall of blocks a column map cannot climb
        # (tests/ walks into it in 3D)
        out["swim" if swim else "foot"] = {"%s@%d,%d" % (s.kind, s.x, s.y): near(s) for s in sites if s.kind != "colosseum"}
        out["swim" if swim else "foot"]["_open_fraction"] = float(r.mean())
    return out
