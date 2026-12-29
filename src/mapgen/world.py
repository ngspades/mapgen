"""The generation pipeline: terrain -> biomes -> sites -> roads -> voxels ->
caves -> settlements -> landmarks -> vegetation -> settling. Every stage reads
the map's theme (themes.py)."""

import time

import numpy as np

from . import infra as I
from . import landmarks as LM
from . import skyline as SK
from . import layout as L
from . import nature as N
from . import roads as R
from . import settle as SE
from . import structures as ST
from . import terrain as T
from . import themes
from . import voxels as V
from .noise import _hash, fbm, grid, slope_of


def by_size(size, at512, at1024, at2048):
    """a count that grows with the map: what a 512, a 1024 and a 2048 side get"""
    return at512 if size <= 512 else at1024 if size <= 1024 else at2048


class Gen:
    def __init__(self, size=512, seed=1, log=print, villages=None, theme=None):
        self.size = size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.log = log
        self.theme = themes.get(theme)
        if villages is None:
            a, b = self.theme.villages or (4, 10)
            villages = by_size(size, a, b, round(b * 2.4))
        self.villages = villages
        self.t0 = time.time()
        self.world = None
        self.sites = []
        self.roads = []
        self.rivers = []
        self.marks = {}
        self.city_info = {}
        self.skyline = {}

    def step(self, msg):
        self.log("[%5.1fs] %s" % (time.time() - self.t0, msg))

    # ------------------------------------------------------------ stage 1
    def terrain(self):
        S, seed, th = self.size, self.seed, self.theme
        if th.custom_height:
            elev, ridge, self.marks = getattr(T, th.custom_height)(S, seed, th)
        else:
            elev, ridge = T.make_height(S, seed, th=th)
        self.step("height field (%s)" % th.name)
        nriv = th.rivers if th.rivers is not None else by_size(S, 3, 7, 16)
        if nriv:
            elev, self.rivers = T.carve_rivers(elev, seed, self.rng, nriv)
        self.step("%d rivers" % len(self.rivers))
        self.top_mat = np.zeros((S, S), np.uint8)
        if th.terraces:
            elev, flat, riser = T.terrace(elev, seed)
            self.top_mat[flat] = V.PADDY
            self.top_mat[riser] = V.GRASS_LUSH
            self.step("rice terraces on %.0f%% of the map" % (100.0 * (flat | riser).mean()))
        self.biome, self.temp, self.moist, self.slope = T.classify(elev, ridge, S, seed, th)
        self.ridge = ridge
        self.elev = elev
        self.claim = np.zeros((S, S), np.uint8)   # 1 road, 2 settlement, 3 structure: no trees here
        self.step("biomes")

    def settle(self):
        S = self.size
        X, Y = grid(S)
        prefer = None
        if "city_hint" in self.marks:
            hx, hy = self.marks["city_hint"]
            prefer = 1.6 * np.exp(-((X - hx) ** 2 + (Y - hy) ** 2) / (2 * 55.0 ** 2))
        self.sites = R.pick_sites(self.elev, self.biome, self.slope, S, self.rng, self.villages, self.theme, prefer,
                                  colosseum=V.DEPTH > 64 and self.theme.sky_floors > 0)
        if "corcovado" in self.marks:
            # the summit the statue stands on, and where the road up it begins
            px, py = self.marks["corcovado"]
            city = self.sites[0]
            a = np.arctan2(city.y - py, city.x - px) + 0.9
            bx, by = int(px + np.cos(a) * 60), int(py + np.sin(a) * 60)
            top = R.Site("summit", px, py, 5, 42)
            top.link = False
            foot = R.Site("trailhead", bx, by, 5, int(np.clip(self.elev[bx, by], 6, 20)))
            self.sites += [foot, top]
            self.marks["trail"] = (bx, by, a)
        self.elev, fixed = R.flatten_sites(self.elev, self.sites, self.seed)
        self.fixed = fixed
        # the ring around levelled ground is a cut into the hillside: let it slump,
        # the levelled ground itself stays put
        self.elev = T.thermal_erosion(self.elev, iters=16, talus=1.8, fixed=fixed)
        for (cx, cy, rad, h) in self.marks.get("domes", ()):
            dome = T.dome_field(S, cx, cy, rad, h, self.seed)
            self.elev = np.maximum(self.elev, np.where(dome > 0, dome + 2.0, -99.0))
            self.top_mat[dome > 1.0] = V.GRANITE
        # no paddies under a town
        for s in self.sites:
            self.top_mat[np.hypot(X - s.x, Y - s.y) < s.radius + 26] = 0
        self.slope = slope_of(self.elev)
        self.step("sites: %s" % ", ".join(repr(s) for s in self.sites))

    def build_roads(self):
        th = self.theme
        net = R.connect(self.sites, self.elev, self.rng, self.seed)
        if "trail" in self.marks:
            # the road up Corcovado: a spiral from its foot to the summit
            px, py = self.marks["corcovado"]
            bx, by, a0 = self.marks["trail"]
            t = np.linspace(0.0, 1.0, 400)
            rad = 60.0 + (2.0 - 60.0) * t ** 0.9
            ang = a0 + t * 2 * np.pi * 1.45
            pts = np.stack([px + np.cos(ang) * rad, py + np.sin(ang) * rad], axis=1)
            net.append((T.resample(pts, 1.0), "trail"))
        for pts, kind in net:
            r, flags, g = R.profile(pts, self.elev, self.fixed)
            hw = 3.0 if kind == "highway" else 2.4
            mat = th.highway if kind == "highway" else th.road
            line = V.ROAD_LINE if (kind == "highway" and th.highway == V.ASPHALT) else None
            if kind == "trail":
                flags[:] = 0                       # never a tunnel or a viaduct: a ledge cut in the rock
                hw, mat = 2.2, V.COBBLE
            self.roads.append(R.Road(pts, r, flags, hw, kind))
            R.grade(self.elev, self.top_mat, pts, r, flags, hw, mat, line, self.claim, fixed=self.fixed)
        nb = sum(int((rd.flags == R.BRIDGE_FLAG).any()) for rd in self.roads)
        nt = sum(int((rd.flags == R.TUNNEL_FLAG).any()) for rd in self.roads)
        self.step("%d roads, %d with bridges, %d with tunnels" % (len(self.roads), nb, nt))

    # ------------------------------------------------------------ stage 2
    def _fields(self, water):
        """a patchwork of crops over the open plains, each patch its own crop and
        its own rows, a strip of grass between two patches"""
        th = self.theme
        S = self.size
        X, Y = grid(S)
        cw, ch = 46, 34
        ci, cj = np.floor(X / cw).astype(np.int64), np.floor(Y / ch).astype(np.int64)
        h = _hash(ci, cj, self.seed + 700)
        pick = np.minimum((_hash(ci, cj, self.seed + 701) * len(th.crops)).astype(int), len(th.crops) - 1)
        rows_x = _hash(ci, cj, self.seed + 702) > 0.5
        crop = np.array(th.crops, np.uint8)[pick]
        b = self.biome
        ok = (h < th.fields) & ((b == T.PLAINS) | (b == T.SAVANNA)) & (self.slope < 0.8) & (self.top_mat == 0) \
            & ~water & (self.claim == 0) & (self.elev < 26) & (self.elev > 1.5)
        ok &= ((X % cw) >= 2) & ((Y % ch) >= 2)
        for s in self.sites:
            ok &= np.hypot(X - s.x, Y - s.y) > s.radius + 10
        along = np.where(rows_x, X, Y).astype(int)
        row2 = (along // 2) % 2 == 0
        out = crop.copy()
        out = np.where((crop == V.FARM) & row2, V.FARM2, out)
        out = np.where((crop == V.FARM2) & row2, V.FARM, out)
        out = np.where((crop == V.VINE) & (along % 3 != 0), V.GRASS_DRY, out)
        out = np.where((crop == V.CORN) & (along % 3 == 0), V.FARM, out)
        self.top_mat[ok] = out[ok]
        self.field_mask = ok
        return float(ok.mean())

    def fill_voxels(self):
        S = self.size
        th = self.theme
        w = V.World(S)
        self.world = w
        e = np.rint(self.elev).astype(np.int16)
        water = e <= 0
        g = np.clip(V.WATER_Z - e, 3, V.WATER_Z).astype(np.int16)
        b = self.biome
        rock, rock_dark, deep = th.stone or (V.ROCK, V.ROCK_DARK, V.ROCK)
        if th.fields > 0:
            self.step("fields on %.0f%% of the map" % (100.0 * self._fields(water)))
        top_by_biome = np.zeros(9, np.uint8)
        top_by_biome[T.SNOW] = V.SNOW
        top_by_biome[T.ROCK] = V.ROCK
        top_by_biome[T.BEACH] = V.SAND
        top_by_biome[T.DESERT] = V.DESERT_SAND
        top_by_biome[T.SAVANNA] = V.GRASS_DRY
        top_by_biome[T.PLAINS] = V.GRASS
        top_by_biome[T.FOREST] = V.GRASS_LUSH
        top_by_biome[T.SWAMP] = V.MUD
        top_by_biome[T.TAIGA] = V.GRASS_LUSH
        top = np.where(self.top_mat > 0, self.top_mat, top_by_biome[b]).astype(np.uint8)
        top[water] = V.WATER
        steep = (slope_of(self.elev) > 1.5) | (self.elev > th.rock_elev)
        top = np.where(steep & (self.top_mat == 0) & ~water & (b != T.SNOW) & (b != T.DESERT), V.ROCK, top).astype(np.uint8)
        # rock is never one colour: patches of dark stone, scree, bare earth
        X, Y = grid(S)
        rv = fbm(X / 9.0, Y / 9.0, self.seed + 410, 3)
        rock_var = np.where(rv < 0.30, rock_dark, np.where(rv > 0.78, V.GRAVEL if th.stone is None else rock,
                                                          np.where((rv > 0.62) & (self.elev < 30), V.DIRT, rock))).astype(np.uint8)
        top = np.where((top == V.ROCK) | (top == V.GRANITE), rock_var, top).astype(np.uint8)
        sub = np.where(steep | (b == T.ROCK) | (b == T.SNOW), rock, V.DIRT).astype(np.uint8)
        sub = np.where(b == T.DESERT, V.DESERT_SAND, sub).astype(np.uint8)
        sub = np.where((b == T.BEACH) & ~steep, V.SAND, sub).astype(np.uint8)
        self.top_mat = top
        self.ground = g
        zs = np.arange(V.DEPTH, dtype=np.int16)[None, None, :]
        CH = 64
        for x0 in range(0, S, CH):
            x1 = min(S, x0 + CH)
            depth = zs - g[x0:x1, :, None]
            m = np.where(depth < 0, 0, np.where(depth == 0, top[x0:x1, :, None], np.where(depth <= 3, sub[x0:x1, :, None], deep)))
            w.mat[x0:x1] = m.astype(np.uint8)
        w.mat[:, :, V.WATER_Z] = np.where(water, V.WATER, deep)
        self.step("voxel terrain filled")
        return w

    # ------------------------------------------------------------ stage 3
    def structures(self):
        w = self.world
        S = self.size
        ctx = ST.Ctx(w, self.claim, self.rng, self.seed)
        self.ctx = ctx
        elev_i = np.rint(self.elev).astype(np.int16)
        n_caves = by_size(S, 3, 8, 20)
        avoid = [(s.x, s.y, s.radius + 45) for s in self.sites]
        avoid += [(cx, cy, rad + 30) for (cx, cy, rad, h) in self.marks.get("domes", ())]
        self.caves = I.build_caves(w, self.rng, self.seed, elev_i, n_caves, avoid)
        self.step("%d cave passages" % len(self.caves))
        nb = nt = 0
        for road in self.roads:
            nb += I.build_bridges(w, road, self.claim)
            nt += I.build_tunnels(w, road, self.claim)
        self.n_bridges, self.n_tunnels = nb, nt
        self.step("%d bridges, %d road tunnels" % (nb, nt))
        bases = [s for s in self.sites if s.kind.startswith("base")]
        for s in self.sites:
            if s.kind == "city":
                info = L.build_city(ctx, s, self)
                self.step("city: %s" % info)
            elif s.kind == "village":
                ab = L.build_village(ctx, s, self)
                self.step("village at %d,%d%s" % (s.x, s.y, " (abandoned)" if ab else ""))
            elif s.kind == "farm":
                L.build_farm(ctx, s, self)
                self.step("farm at %d,%d" % (s.x, s.y))
            elif s.kind == "harbor":
                L.build_harbor(ctx, s, self, np.rint(self.elev))
                self.step("harbor at %d,%d" % (s.x, s.y))
            elif s.kind == "castle":
                LM.castle(ctx, s.x, s.y, ST.ground_z(ctx, s.x, s.y, 5))
                self.step("castle at %d,%d" % (s.x, s.y))
            elif s.kind == "colosseum":
                gz = V.WATER_Z - int(round(s.elev))
                if SK.colosseum(ctx, s.x, s.y, gz):
                    self.skyline["colosseum"] = (s.x, s.y, int(s.elev))
                    self.step("colosseum at %d,%d (arena floor at elevation %d)" % (s.x, s.y, s.elev))
                else:
                    self.step("colosseum at %d,%d did not fit" % (s.x, s.y))
            elif s.kind == "temple":
                LM.temple(ctx, s.x, s.y, ST.ground_z(ctx, s.x, s.y, 5))
                self.step("temple at %d,%d" % (s.x, s.y))
            elif s.kind.startswith("base"):
                other = [b for b in bases if b is not s][0]
                L.build_base(ctx, s, self, (other.x, other.y), np.rint(self.elev))
                self.step("base at %d,%d" % (s.x, s.y))
        for name in self.theme.landmarks:
            for line in getattr(LM, name)(ctx, self):
                self.step(line)
        placed, boulders = N.plant(ctx, self)
        self.step("%d trees and bushes, %d boulders" % (placed, boulders))
        removed, hard = SE.settle(w, self.rng)
        self.floating_removed = (removed, hard)
        self.step("settled: %d floating voxels removed (%d of buildings, now rubble)" % (removed, hard))

    def spawns(self):
        """each base's spawn rectangle: the courtyard strip beside the command hall,
        inside the wall and clear of every building"""
        out = {}
        for s in self.sites:
            if s.kind.startswith("base"):
                out[s.kind] = (s.x - 7, s.y + 9, s.x + 7, s.y + 20)
        return out

    def check_spawns(self):
        """every spawn rectangle must be dry open ground, flat enough to stand on"""
        from . import check
        top = check.walk_surface(self.world)
        problems = []
        for k, (x0, y0, x1, y1) in self.spawns().items():
            t = top[x0:x1, y0:y1]
            if (t >= V.WATER_Z).any():
                problems.append("%s: water in the spawn" % k)
            if int(t.max()) - int(t.min()) > 2:
                problems.append("%s: the spawn is not level (%d..%d)" % (k, t.min(), t.max()))
            if (self.claim[x0:x1, y0:y1] != 3).any():
                problems.append("%s: spawn is not inside the walled compound" % k)
        return problems
