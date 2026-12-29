"""Generate a world, trying seeds until one passes the acceptance checks."""

import numpy as np

from . import check
from . import voxels as V
from .world import Gen


def gates(g):
    """checks on the layout (before any voxel exists): is it worth building?"""
    land = float((g.elev > 0.5).mean())
    bases = [s for s in g.sites if s.kind.startswith("base")]
    if len(bases) != 2:
        return False, "no two bases"
    d = float(np.hypot(bases[0].x - bases[1].x, bases[0].y - bases[1].y))
    city = g.sites[0]
    if city.kind != "city" or city.score < 0.40:
        return False, "no good ground for the city (%.2f)" % city.score
    if land < g.theme.min_land:
        return False, "too much water (%.0f%% land)" % (land * 100)
    if d < g.theme.min_base_dist:
        return False, "the bases are only %d blocks apart" % d
    return True, "ok"


def accept(g):
    """checks on the finished world; returns (ok, why, reachability report)"""
    rep = check.report(g.world, g.sites)
    if g.theme.need_bridge and g.n_bridges == 0:
        return False, "no bridge (the roads never cross water)", rep
    if len(g.caves) < g.theme.min_caves:
        return False, "only %d cave passages" % len(g.caves), rep
    problems = g.check_spawns()
    if problems:
        return False, "; ".join(problems), rep
    lost = [k for k, v in rep["foot"].items() if k.startswith("base") and not v]
    if lost:
        return False, "not reachable on foot: " + ", ".join(lost), rep
    return True, "ok", rep


def generate(size=512, seed=1, tries=16, villages=None, log=print, theme=None, height=64):
    """returns (gen, seed, reachability report); raises RuntimeError when no
    seed from `seed` to `seed + tries - 1` gives an acceptable world. `height` is
    the map's layers (64, or 128 for sky over the same land)"""
    V.set_height(height)
    for _ in range(tries):
        g = Gen(size, seed, log=log, villages=villages, theme=theme)
        g.terrain()
        g.settle()
        ok, why = gates(g)
        if ok:
            g.build_roads()
            g.fill_voxels()
            g.structures()
            ok, why, rep = accept(g)
            if ok:
                return g, seed, rep
        log("seed %d rejected: %s" % (seed, why))
        seed += 1
    raise RuntimeError("no seed gave an acceptable world")
