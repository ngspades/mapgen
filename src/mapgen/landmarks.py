"""Landmarks: the buildings and monuments that tell a map's theme at a glance.

Each takes the context, a place and the ground's z there (the top cell of the
ground; z grows downwards, so "up" is z - 1). Everything is built joined face
to face, so nothing falls when a block near it is shot away.
"""

import numpy as np

from . import structures as ST
from . import voxels as V

AIR = V.AIR


def _claim(ctx, x, y, r, val=3):
    x0, x1 = max(0, int(x - r)), min(ctx.S, int(x + r + 1))
    y0, y1 = max(0, int(y - r)), min(ctx.S, int(y + r + 1))
    sub = ctx.claim[x0:x1, y0:y1]
    np.maximum(sub, val, out=sub)


def _line(ctx, a, b, mat):
    """a face-connected line of voxels between two points"""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]), abs(b[2] - a[2]))) + 1
    pts = [(int(round(a[0] + (b[0] - a[0]) * t / n)), int(round(a[1] + (b[1] - a[1]) * t / n)),
            int(round(a[2] + (b[2] - a[2]) * t / n))) for t in range(n + 1)]
    for c in ST.path6(pts):
        ctx.w.put_if_air(c[0], c[1], c[2], mat)


# ---------------------------------------------------------------- the Middle East


def minaret(ctx, x, y, gz, h=18):
    w = ctx.w
    x, y = int(x), int(y)
    zt = ST.ground_z(ctx, x, y, 0)
    for k in range(1, h + 1):
        for dx in (0, 1):
            for dy in (0, 1):
                w.put(x + dx, y + dy, zt - k, V.SANDSTONE if (k % 6) else V.WHITEWASH)
    for dx in range(-1, 3):                                   # the balcony
        for dy in range(-1, 3):
            w.put_if_air(x + dx, y + dy, zt - h + 4, V.WHITEWASH)
    for dx in (0, 1):
        for dy in (0, 1):
            w.put(x + dx, y + dy, zt - h - 1, V.TEAL)
    w.put(x, y, zt - h - 2, V.TEAL)
    w.put(x, y, zt - h - 3, V.GOLD)


def mosque(ctx, x, y, gz, small=False):
    wx, wy = (13, 11) if small else (19, 17)
    style = dict(ST.STYLES["sandstone"], dome=V.TEAL if ctx.rng.random() < 0.5 else V.GOLD)
    ST.building(ctx, x, y, wx, wy, 0.0, gz, 1 if small else 2, style, roof="dome", door_v=1, partition=False)
    hx, hy = wx // 2 + 2, wy // 2 + 2
    corners = ((-hx, -hy),) if small else ((-hx, -hy), (hx - 1, -hy), (-hx, hy - 1), (hx - 1, hy - 1))
    for dx, dy in corners:
        minaret(ctx, x + dx, y + dy, gz, 14 if small else 20)
    _claim(ctx, x, y, max(hx, hy) + 2)


# ---------------------------------------------------------------- Europe


def church(ctx, x, y, gz, small=False):
    """a nave under a steep roof and a bell tower with a spire at its far end"""
    wx, wy = (9, 15) if small else (11, 21)
    ST.building(ctx, x, y + 3, wx, wy, 0.0, gz, 2, "stone", roof="steep", door_v=1, partition=False)
    ST.building(ctx, x, y + 3 - wy // 2 - 3, 7, 7, 0.0, gz, 3 if small else 4, "stone", roof="spire", partition=False,
                door_v=-1)
    _claim(ctx, x, y, wy // 2 + 8)


def castle(ctx, x, y, gz):
    """a square curtain wall with battlements, a round tower at each corner, a
    gateway in each side and a keep inside"""
    w = ctx.w
    S = ctx.S
    H = 20
    x, y = int(x), int(y)
    _claim(ctx, x, y, H * 1.45)
    for i in range(-H, H + 1):
        for side in range(4):
            for th in (0, 1):
                if side == 0:
                    px, py = x + i, y - H - th
                elif side == 1:
                    px, py = x + i, y + H + th
                elif side == 2:
                    px, py = x - H - th, y + i
                else:
                    px, py = x + H + th, y + i
                if not (2 < px < S - 3 and 2 < py < S - 3):
                    continue
                zt = int(np.argmax(w.mat[px, py] > 0))
                top = gz - 8                                  # one level all round, whatever the ground does
                gate = abs(i) <= 2                       # a gateway in the middle of every side
                if gate:
                    continue                                  # open to the sky: a gap in the wall
                for z in range(top, zt):
                    w.put(px, py, z, V.STONE)
                if th == 1 and i % 2 == 0:
                    w.put(px, py, top - 1, V.STONE)           # merlons on the outer face
    for cx, cy in ((-H, -H), (H, -H), (-H, H), (H, H)):
        tx, ty = x + cx, y + cy
        zt = ST.ground_z(ctx, tx, ty, 1)
        ST.tower(ctx, tx, ty, 4.2, zt, zt - (gz - 12), V.STONE, V.STONE)
        for a in range(0, 360, 45):                           # battlements
            w.put(int(round(tx + 3 * np.cos(np.radians(a)))), int(round(ty + 3 * np.sin(np.radians(a)))), gz - 13, V.STONE)
    ST.building(ctx, x, y - 5, 15, 13, 0.0, gz, 3, "stone", door_v=1, partition=True, apron_mat=V.COBBLE)
    for k in (1, 2, 3):                                       # a flag over the keep
        w.put(x - 6, y - 10, gz - 3 * ST.STOREY - 1 - k, V.TIMBER if k < 3 else V.LACQUER)
    w.put(x - 5, y - 10, gz - 3 * ST.STOREY - 4, V.LACQUER)


def windmill(ctx, x, y, gz):
    w = ctx.w
    x, y = int(x), int(y)
    h = 11
    ST.tower(ctx, x, y, 3.0, gz, h, V.WHITEWASH, V.ROOF_RED)
    w.ball(x, y, gz - h, 3.0, V.ROOF_RED, rz=2.2)
    hz = gz - h + 2
    for k in (3, 4):
        w.put(x, y + k, hz, V.WOOD_DARK)                      # the shaft out of the cap
    for d in range(1, 7):                                     # four sails in the plane y + 4
        for dx, dz in ((d, 0), (-d, 0), (0, d), (0, -d)):
            w.put_if_air(x + dx, y + 4, hz + dz, V.WOOD)
            if d >= 2:
                sx, sz = (0, 1) if dz == 0 else (1, 0)
                w.put_if_air(x + dx + sx, y + 4, hz + dz + sz, V.WHITE)
    _claim(ctx, x, y, 7)


def hay(ctx, x, y):
    zt = ST.ground_z(ctx, x, y, 0)
    if zt >= V.WATER_Z - 1:
        return
    for dx in (0, 1):
        for dy in (0, 1):
            for k in (1, 2):
                ctx.w.put_if_air(x + dx, y + dy, zt - k, V.HAY)


# ---------------------------------------------------------------- Asia


def torii(ctx, x, y, gz, along_x=True):
    w = ctx.w
    x, y = int(x), int(y)
    ax = (1, 0) if along_x else (0, 1)
    for s in (-3, 3):
        px, py = x + ax[0] * s, y + ax[1] * s
        zt = ST.ground_z(ctx, px, py, 0)
        for z in range(gz - 7, zt):
            w.put(px, py, z, V.LACQUER)
    for s in range(-5, 6):
        w.put(x + ax[0] * s, y + ax[1] * s, gz - 8, V.TIMBER)
        if abs(s) <= 4:
            w.put(x + ax[0] * s, y + ax[1] * s, gz - 7, V.LACQUER)
        if abs(s) <= 3:
            w.put_if_air(x + ax[0] * s, y + ax[1] * s, gz - 5, V.LACQUER)


def pagoda(ctx, x, y, gz, floors=5):
    ST.building(ctx, x, y, 11, 11, 0.0, gz, floors, "lacquer", roof="pagoda", door_v=1, partition=False)
    _claim(ctx, x, y, 9)


def lantern(ctx, x, y):
    zt = ST.ground_z(ctx, x, y, 0)
    for k, m in ((1, V.STONE), (2, V.STONE), (3, V.LAMP), (4, V.STONE)):
        ctx.w.put_if_air(x, y, zt - k, m)


def shrine(ctx, x, y, gz):
    ST.building(ctx, x, y, 15, 11, 0.0, gz, 1, "paper", roof="pagoda", door_v=1, partition=False)
    torii(ctx, x, y + 12, gz)


def temple(ctx, x, y, gz):
    """a pagoda, a prayer hall, a gate and lanterns along the way in, cherry trees"""
    x, y = int(x), int(y)
    _claim(ctx, x, y, 27, 2)
    pagoda(ctx, x - 9, y - 8, gz)
    ST.building(ctx, x + 8, y - 8, 17, 11, 0.0, gz, 1, "paper", roof="pagoda", door_v=1, partition=False)
    torii(ctx, x, y + 20, gz)
    torii(ctx, x, y + 12, gz)
    for yy in range(y + 2, y + 20, 5):
        lantern(ctx, x - 3, yy)
        lantern(ctx, x + 3, yy)
    for dx, dy in ((-18, 8), (18, 8), (-14, 18), (14, 18)):
        ST.tree(ctx, x + dx, y + dy, ST.ground_z(ctx, x + dx, y + dy, 0), "cherry", ctx.rng)


# ---------------------------------------------------------------- Rio de Janeiro


def cristo(ctx, x, y):
    """Christ the Redeemer: a soapstone figure with its arms spread, on a dark
    pedestal, facing the sea (south, +y)"""
    w = ctx.w
    x, y = int(x), int(y)
    gz = ST.ground_z(ctx, x, y, 2)
    # the terrace round it
    for dx in range(-6, 7):
        for dy in range(-6, 7):
            if dx * dx + dy * dy <= 40:
                zt = int(np.argmax(w.mat[x + dx, y + dy] > 0))
                for z in range(gz, max(gz + 1, zt)):
                    w.put(x + dx, y + dy, z, V.GRANITE)
                for z in range(max(1, gz - 20), gz):
                    w.put(x + dx, y + dy, z, AIR)
                w.put(x + dx, y + dy, gz, V.TILE)
                if 30 < dx * dx + dy * dy and not (abs(dx) <= 1 and dy < 0):
                    w.put(x + dx, y + dy, gz - 1, V.STONE)     # the parapet, open where the road arrives
    w.box(x - 2, y - 2, gz - 3, x + 3, y + 3, gz, V.GRANITE_DARK)      # the pedestal
    b = gz - 3                                                # its top: the figure starts at b - 1
    m = V.SOAPSTONE
    w.box(x - 1, y - 1, b - 3, x + 2, y + 2, b, m)            # the robe's hem
    w.box(x - 1, y, b - 9, x + 2, y + 2, b - 3, m)            # the body
    w.box(x - 2, y, b - 9, x + 3, y + 1, b - 8, m)            # the sleeves' drape
    w.box(x - 5, y, b - 10, x + 6, y + 1, b - 9, m)
    w.box(x - 7, y, b - 11, x + 8, y + 1, b - 10, m)          # the arms, spread
    w.box(x - 1, y, b - 11, x + 2, y + 2, b - 9, m)           # the shoulders
    w.box(x, y, b - 13, x + 1, y + 2, b - 11, m)              # the head
    _claim(ctx, x, y, 8)
    return gz


def _station(ctx, x, y):
    w = ctx.w
    x, y = int(x), int(y)
    zt = ST.ground_z(ctx, x, y, 2)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            z0 = int(np.argmax(w.mat[x + dx, y + dy] > 0))
            for z in range(zt, max(zt + 1, z0)):
                w.put(x + dx, y + dy, z, V.CONCRETE)
            for z in range(max(1, zt - 6), zt):
                w.put(x + dx, y + dy, z, AIR)
            w.put(x + dx, y + dy, zt, V.CONCRETE)
            if abs(dx) == 2 and abs(dy) == 2:
                for k in range(1, 5):
                    w.put(x + dx, y + dy, zt - k, V.METAL)
            w.put(x + dx, y + dy, zt - 5, V.ROOF_GRAY)
    _claim(ctx, x, y, 4)
    return (x, y, zt - 4)


def cable_car(ctx, a, b):
    """a cable between two stations with a car hanging from its middle; the
    cable is one block thick and can be walked"""
    w = ctx.w
    pa, pb = _station(ctx, *a), _station(ctx, *b)
    _line(ctx, pa, pb, V.RAIL)
    mx, my, mz = (pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2, (pa[2] + pb[2]) // 2
    for z in range(mz, mz + 3):
        if w.get(mx, my, z) != AIR:
            mz = z
            break
    w.box(mx - 1, my - 1, mz + 1, mx + 2, my + 2, mz + 4, V.ORANGE)
    w.box(mx - 1, my - 1, mz + 2, mx + 2, my + 2, mz + 3, V.GLASS)
    w.put(mx, my, mz + 2, AIR)


def promenade(ctx, gen):
    """the beach's promenade in black and white waves, an avenue behind it, and
    parasols on the sand"""
    w = ctx.w
    S = ctx.S
    rng = ctx.rng
    top = w.top()
    sea = top >= V.WATER_Z
    dist = np.full((S, S), 99, np.int16)
    reach = sea.copy()
    dist[sea] = 0
    for k in range(1, 40):
        g = reach.copy()
        g[1:] |= reach[:-1]
        g[:-1] |= reach[1:]
        g[:, 1:] |= reach[:, :-1]
        g[:, :-1] |= reach[:, 1:]
        dist[g & ~reach] = k
        reach = g
    X, Y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    city = gen.sites[0]
    elev = V.WATER_Z - top
    # the open sea is to the south: a lagoon's shore gets no promenade
    seaside = Y > gen.marks["coast"] - 60
    near = (np.abs(X - city.x) < city.radius + 130) & seaside & (elev <= 9) & (ctx.claim != 3)
    wave = np.sin(X * 0.8) * 1.4
    walk = near & (dist >= 25) & (dist <= 30)
    band = np.floor((dist - 25 + wave) / 1.5).astype(int) % 2 == 0
    xs, ys = np.nonzero(walk)
    w.mat[xs, ys, top[xs, ys]] = np.where(band[xs, ys], V.WHITE, V.ASPHALT)
    road = near & (dist >= 31) & (dist <= 37)
    xs, ys = np.nonzero(road)
    w.mat[xs, ys, top[xs, ys]] = np.where((dist[xs, ys] == 34) & ((xs // 3) % 2 == 0), V.ROAD_LINE, V.ASPHALT)
    ctx.claim[walk | road] = np.maximum(ctx.claim[walk | road], 1)
    # parasols
    sand = seaside & (dist >= 7) & (dist <= 21) & (w.mat[X, Y, top] == V.SAND) & near
    cand = np.argwhere(sand)
    n = 0
    if len(cand):
        for i in rng.permutation(len(cand))[:max(30, len(cand) // 22)]:
            x, y = int(cand[i][0]), int(cand[i][1])
            if not (4 < x < S - 4 and 4 < y < S - 4) or (ctx.claim[x - 2:x + 3, y - 2:y + 3] > 0).any():
                continue
            z = int(top[x, y])
            col = (V.AWNING_RED, V.AWNING_BLUE, V.CYAN, V.ORANGE, V.LIME, V.WHITE)[int(rng.integers(6))]
            w.put_if_air(x, y, z - 1, V.WOOD)
            w.put_if_air(x, y, z - 2, V.WOOD)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    w.put_if_air(x + dx, y + dy, z - 3, col)
            ctx.claim[x - 1:x + 2, y - 1:y + 2] = 3
            n += 1
    return int(walk.sum()), n


def favela(ctx, gen):
    """a hillside packed with small houses in brick and bright paint, each on its
    own cut in the slope, a blue water tank on many roofs"""
    rng = ctx.rng
    w = ctx.w
    S = ctx.S
    from .noise import blur, grid
    X, Y = grid(S)
    city = gen.sites[0]
    d = np.hypot(X - city.x, Y - city.y)
    ok = (gen.slope > 0.22) & (gen.slope < 1.7) & (gen.elev > 8) & (gen.elev < 36) & (ctx.claim == 0) \
        & (d > city.radius + 14) & (d < city.radius + 170)
    px, py = gen.marks["corcovado"]
    ok &= np.hypot(X - px, Y - py) > 78
    score = blur(ok.astype(np.float32), 20, 2)
    score[:40] = score[-40:] = 0
    score[:, :40] = score[:, -40:] = 0
    cx, cy = np.unravel_index(int(np.argmax(score)), score.shape)
    if score[cx, cy] < 0.15:
        return None, 0
    walls = (V.BRICK, V.BRICK, V.BRICK_TAN, V.PINK, V.ORANGE, V.CYAN, V.LIME, V.PLASTER_YEL, V.PLASTER_BLUE, V.WHITEWASH)
    roofs = (V.CONCRETE, V.ROOF_TERRA, V.METAL, V.CONCRETE)
    n = 0
    for _ in range(1400):
        if n >= 85:
            break
        a, r = rng.uniform(0, 2 * np.pi), 42.0 * np.sqrt(rng.random())
        hx, hy = int(cx + np.cos(a) * r), int(cy + np.sin(a) * r)
        wx, wy = int(rng.integers(5, 8)), int(rng.integers(5, 7))
        if not (12 < hx < S - 12 and 12 < hy < S - 12) or gen.elev[hx, hy] < 6 or gen.slope[hx, hy] > 2.2:
            continue
        if (ctx.claim[hx - wx // 2 - 1:hx + wx // 2 + 2, hy - wy // 2 - 1:hy + wy // 2 + 2] > 0).any():
            continue
        wall = walls[int(rng.integers(len(walls)))]
        style = dict(wall=wall, roof=roofs[int(rng.integers(len(roofs)))], trim=wall, base=wall, plain=True)
        floors = 1 if rng.random() < 0.55 else 2
        gz = ST.ground_z(ctx, hx, hy, 2)
        if gz - floors * ST.STOREY < 4:
            continue
        box = ST.building(ctx, hx, hy, wx, wy, 0.0, gz, floors, style, partition=False, detail=False,
                          apron_mat=V.CONCRETE, door_v=1 if rng.random() < 0.5 else -1)
        if box is None:
            continue
        if rng.random() < 0.5:                                # the water tank
            zr = gz - floors * ST.STOREY - 1
            w.box(hx - 1, hy - 1, zr - 1, hx + 1, hy + 1, zr + 1, V.AWNING_BLUE)
        n += 1
    return (int(cx), int(cy)), n


def rio(ctx, gen):
    """Rio's landmarks; returns the lines to log"""
    out = []
    px, py = gen.marks["corcovado"]
    gz = cristo(ctx, px, py)
    out.append("Christ the Redeemer on Corcovado at %d,%d (summit %d blocks up)" % (px, py, V.WATER_Z - gz))
    sx, sy = gen.marks["sugarloaf"]
    ux, uy = gen.marks["urca"]
    cable_car(ctx, (ux, uy), (sx, sy))
    # the lower line, from the shore up to the first hill
    top = ctx.w.top()
    best = None
    for a in np.linspace(0, 2 * np.pi, 36, endpoint=False):
        for r in range(16, 70, 2):
            x, y = int(ux + np.cos(a) * r), int(uy + np.sin(a) * r)
            if 4 < x < ctx.S - 4 and 4 < y < ctx.S - 4 and V.WATER_Z - 11 <= top[x, y] < V.WATER_Z - 1 and ctx.claim[x, y] == 0:
                if best is None or r < best[2]:
                    best = (x, y, r)
                break
    if best:
        cable_car(ctx, (best[0], best[1]), (ux - 3, uy))
    out.append("Sugarloaf at %d,%d with its cable car%s" % (sx, sy, "" if best else " (no shore station)"))
    cells, parasols = promenade(ctx, gen)
    out.append("beach promenade: %d cells of waves, %d parasols" % (cells, parasols))
    where, houses = favela(ctx, gen)
    out.append("favela: %d houses%s" % (houses, " at %d,%d" % where if where else ""))
    gen.rio_info = dict(cristo=(px, py), favela=where, houses=houses, promenade=cells)
    return out
