"""Buildings and other structures placed into the voxel world.

Every building is a rotated rectangle (it follows the curve of its street),
built level by level from numpy masks. z grows downwards, so "up" is z - 1:
the ground's top cell is at z = gz, level k of a building is z = gz - 1 - k.
A storey is 4 levels: three of air and a slab (the next storey's floor).
"""

import numpy as np

from . import voxels as V
from .noise import hash3

AIR = V.AIR
# a storey is this many levels: four of air (a player is under three tall) and the slab
STOREY = 5


class Ctx:
    def __init__(self, world, claim, rng, seed):
        self.w = world
        self.claim = claim
        self.rng = rng
        self.seed = seed
        self.S = world.size


def frame(cx, cy, wx, wy, theta, pad=2):
    """bounding box and the local (u, v) of every cell of a rotated rectangle"""
    R = np.hypot(wx, wy) / 2.0 + pad
    x0, x1 = int(cx - R), int(cx + R + 2)
    y0, y1 = int(cy - R), int(cy + R + 2)
    X = np.arange(x0, x1, dtype=np.float32)[:, None]
    Y = np.arange(y0, y1, dtype=np.float32)[None, :]
    c, s = round(float(np.cos(theta)), 9), round(float(np.sin(theta)), 9)
    dx, dy = X - cx, Y - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return x0, x1, y0, y1, u, v


def snap(cx, cy, wx, wy, theta):
    """put the centre of an axis-aligned building on the lattice, so its walls
    are exactly one cell thick and its sides straight: a width of n cells is
    centred on a cell when n is odd and on a cell edge when it is even"""
    quarter = abs(np.cos(theta)) < 0.5
    sx, sy = (wy, wx) if quarter else (wx, wy)
    ox = 0.0 if sx % 2 else 0.5
    oy = 0.0 if sy % 2 else 0.5
    return round(cx - ox) + ox, round(cy - oy) + oy


def clip_bbox(S, x0, x1, y0, y1):
    return max(0, x0), min(S, x1), max(0, y0), min(S, y1)


def level_ground(ctx, x0, x1, y0, y1, mask, gz, surf):
    """make the masked columns have their ground top at z = gz (cut above, fill
    below) with `surf` as the top material"""
    w = ctx.w
    S = ctx.S
    cx0, cx1, cy0, cy1 = clip_bbox(S, x0, x1, y0, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    m = mask[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
    sub = w.mat[cx0:cx1, cy0:cy1, :]
    zs = np.arange(V.DEPTH)[None, None, :]
    m3 = m[:, :, None]
    sub[m3 & (zs < gz)] = AIR
    fill = m3 & (zs >= gz) & (zs < V.WATER_Z) & (sub == AIR)
    sub[fill] = V.DIRT
    top = sub[:, :, gz]
    top[m] = surf


def ground_z(ctx, cx, cy, r=3):
    """median ground z around a point"""
    w = ctx.w
    cx = min(max(cx, r + 1), ctx.S - r - 2)
    cy = min(max(cy, r + 1), ctx.S - r - 2)
    x0, x1 = int(max(0, cx - r)), int(min(ctx.S, cx + r + 1))
    y0, y1 = int(max(0, cy - r)), int(min(ctx.S, cy + r + 1))
    top = np.argmax(w.mat[x0:x1, y0:y1] > 0, axis=2)
    return int(np.median(top))


STYLES = {
    "brick": dict(wall=V.BRICK, roof=V.ROOF_GRAY, trim=V.CONCRETE, base=V.ROCK_DARK),
    "tan": dict(wall=V.BRICK_TAN, roof=V.ROOF_RED, trim=V.PLASTER, base=V.CONCRETE),
    "plaster": dict(wall=V.PLASTER, roof=V.ROOF_TERRA, trim=V.WHITE, base=V.CONCRETE),
    "yellow": dict(wall=V.PLASTER_YEL, roof=V.ROOF_RED, trim=V.WHITE, base=V.BRICK_TAN),
    "blue": dict(wall=V.PLASTER_BLUE, roof=V.ROOF_GRAY, trim=V.WHITE, base=V.CONCRETE),
    "concrete": dict(wall=V.CONCRETE, roof=V.ROOF_GRAY, trim=V.METAL, base=V.ROCK_DARK),
    "wood": dict(wall=V.WOOD, roof=V.ROOF_RED, trim=V.WOOD_DARK, base=V.RUBBLE),
    "metal": dict(wall=V.METAL, roof=V.ROOF_GRAY, trim=V.RAIL, base=V.CONCRETE),
    # the Middle East: sandstone and mud brick, flat roofs with battlements
    "sandstone": dict(wall=V.SANDSTONE, roof=V.SANDSTONE_DARK, trim=V.WHITEWASH, base=V.SANDSTONE_DARK,
                      crenel=True, plain=True, dome=V.TEAL),
    "adobe": dict(wall=V.ADOBE, roof=V.ADOBE, trim=V.SANDSTONE_DARK, base=V.SANDSTONE_DARK, crenel=True, plain=True,
                  dome=V.WHITEWASH),
    "whitewash": dict(wall=V.WHITEWASH, roof=V.TILE, trim=V.SANDSTONE, base=V.SANDSTONE, plain=True, dome=V.GOLD),
    # Europe: half-timbered upper floors over a stone ground floor, slate or tile
    "timber": dict(wall=V.PLASTER, roof=V.ROOF_RED, trim=V.TIMBER, base=V.STONE, ground=V.STONE, timber=True),
    "stone": dict(wall=V.STONE, roof=V.ROOF_SLATE, trim=V.CONCRETE, base=V.ROCK_DARK, crenel=True),
    # Asia: lacquered posts, paper walls, dark tiles
    "lacquer": dict(wall=V.LACQUER, roof=V.ROOF_SLATE, trim=V.WOOD_DARK, base=V.STONE, plain=True),
    "paper": dict(wall=V.PAPER, roof=V.ROOF_JADE, trim=V.WOOD_DARK, base=V.STONE, plain=True),
}
CITY_STYLES = ["brick", "tan", "plaster", "yellow", "blue", "concrete"]
AWNINGS = (V.AWNING_RED, V.AWNING_GREEN, V.AWNING_BLUE)
RESIDENTIAL_WALLS = (V.BRICK, V.BRICK_TAN, V.PLASTER, V.PLASTER_YEL, V.WOOD, V.ADOBE, V.WHITEWASH, V.PAPER,
                     V.SANDSTONE, V.LACQUER)


def _shift_any(m):
    """cells next to (4-neighbours of) a cell of m"""
    out = np.zeros_like(m)
    out[1:] |= m[:-1]
    out[:-1] |= m[1:]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def building(ctx, cx, cy, wx, wy, theta, gz, floors, style, *, decay=0.0, pitched=False,
             windows=True, shop=False, door_v=1, partition=True, floor_mat=V.CONCRETE, claim=True,
             hall=False, apron_mat=V.SIDEWALK, detail=True, roof=None):
    """a building whose ground top is at z = gz; wx, wy are its sizes in cells and
    theta a quarter turn (0 or pi/2). Returns its (x0, x1, y0, y1) box.

    A storey is 4 levels: three of air and a slab, the next storey's floor (wood
    or tiles inside, a trim band outside). Each storey has open windows (a
    lintel above, a sill below), a stair to the next and a few pieces of
    furniture; corners are pilasters. The ground floor has a plinth and a
    framed door under a canopy; a shop has a shopfront, a striped awning and a
    sign; flats have balconies. A flat roof has a cornice, a parapet, the stair
    coming up through a railed hatch, air conditioners, maybe a water tank and
    an antenna; a pitched roof a chimney, and its windows shutters.
    `decay` 0..1 ruins it afterwards (holes, no roof, moss, rubble)."""
    w = ctx.w
    rng = ctx.rng
    st = dict(STYLES[style]) if isinstance(style, str) else dict(style)
    st.setdefault("base", V.CONCRETE)
    # the roof: flat (a parapet; "dome" adds a dome on it), gable, steep (a
    # taller gable), pagoda (hipped, wide upturned eaves, an eave at every
    # storey) or spire (a tall pyramid)
    roof = roof or ("gable" if pitched else "flat")
    pitched = roof in ("gable", "steep", "pagoda", "spire")
    dome = roof == "dome"
    cx, cy = snap(cx, cy, wx, wy, theta)
    x0, x1, y0, y1, u, v = frame(cx, cy, wx, wy, theta, pad=3)
    if x0 < 2 or y0 < 2 or x1 > ctx.S - 2 or y1 > ctx.S - 2:
        return None
    hu, hv = (wx - 1) / 2.0 + 0.5, (wy - 1) / 2.0 + 0.5
    eu = hu - np.abs(u)
    ev = hv - np.abs(v)
    e = np.minimum(eu, ev)
    inside = e >= 0
    wall = inside & (e < 1.0)
    interior = inside & ~wall
    corner = wall & (eu < 1.0) & (ev < 1.0)
    # the ground under the building and a one cell apron
    apron = (np.minimum(hu + 1.5 - np.abs(u), hv + 1.5 - np.abs(v)) >= 0)
    level_ground(ctx, x0, x1, y0, y1, apron, gz, apron_mat)
    level_ground(ctx, x0, x1, y0, y1, inside, gz, floor_mat)
    if claim:
        cl = ctx.claim[max(0, x0):min(ctx.S, x1), max(0, y0):min(ctx.S, y1)]
        cl[apron[max(0, x0) - x0:min(ctx.S, x1) - x0, max(0, y0) - y0:min(ctx.S, y1) - y0]] = 3
    along_u = eu < ev                     # a wall on the +-u side runs along v
    param = np.where(along_u, v, u)       # position along the wall
    near_corner = np.abs(np.where(along_u, hv - np.abs(v), hu - np.abs(u))) < 2.0
    H = STOREY * floors                   # levels 0 .. H-1; level H-1 is the roof slab
    front = ~along_u & (np.sign(v) == door_v)            # the door's side (also outside the wall)
    door_u = float(rng.integers(-int(hu * 0.4), int(hu * 0.4) + 1)) if hu > 3 else 0.0
    dw = 2.3 if hall else 1.3
    door = wall & front & (np.abs(u - door_u) < dw)
    door_frame = wall & front & (np.abs(u - door_u) >= dw) & (np.abs(u - door_u) < dw + 1.0)
    # this building's own window pattern
    phase = int(rng.integers(0, 4))
    win_p, win_w = [(4, 2), (5, 3), (5, 2), (3, 2)][int(rng.integers(4))]
    win_h = 3 if (not pitched and not hall and rng.random() < 0.4) else 2
    win = wall & (((np.floor(param) + phase) % win_p) < win_w) & ~near_corner & ~door & ~door_frame
    shopfront = wall & front & ~near_corner & (((np.floor(param) + phase) % 5) != 0) & ~door_frame
    residential = pitched or (not shop and not hall and st["wall"] in RESIDENTIAL_WALLS)
    upper_floor = V.FLOOR_WOOD if residential else V.TILE
    awning = AWNINGS[int(rng.integers(len(AWNINGS)))]
    out1 = (e < 0) & (e >= -1.0)                         # the ring just outside the walls
    cx0, cx1, cy0, cy1 = clip_bbox(ctx.S, x0, x1, y0, y1)
    ox, oy = cx0 - x0, cy0 - y0

    def lay(k, mask, mat, only_air=False, only_mat=None):
        z = gz - 1 - k
        if z < 1 or z >= V.WATER_Z:
            return
        m = mask[ox:ox + cx1 - cx0, oy:oy + cy1 - cy0]
        sub = w.mat[cx0:cx1, cy0:cy1, z]
        if only_air:
            m = m & (sub == AIR)
        if only_mat is not None:
            m = m & (sub == only_mat)
        sub[m] = mat

    for k in range(H):
        lvl = k % STOREY
        if k == H - 1 and not pitched:                       # the flat roof slab
            lay(k, inside, st["roof"])
            if detail:
                lay(k, wall, st["trim"])
            continue
        if lvl == STOREY - 1 and not hall:                   # a storey's ceiling, the next one's floor
            lay(k, interior, upper_floor if k < H - 1 else st["trim"])
            lay(k, wall, st["trim"] if detail else st["wall"])
            continue
        lay(k, wall, st["base"] if (k == 0 and detail) else (st.get("ground", st["wall"]) if k < STOREY else st["wall"]))
        if detail:
            lay(k, corner, st["trim"])
        if hall:
            if k == H - 3:                                   # a row of high windows in a hall
                lay(k, wall & (((np.floor(param) + phase) % 4) < 2) & ~near_corner, AIR)
        elif windows:
            if shop and k < STOREY - 1:
                if lvl >= 1:
                    lay(k, shopfront, AIR)                   # the shop window, a low bulkhead under it
            else:
                if 1 <= lvl <= win_h:
                    lay(k, win, AIR)                         # a window two or three blocks tall
                elif detail and lvl == win_h + 1:
                    lay(k, win, st["trim"])                  # lintel
                elif detail and lvl == 0 and k > 0:
                    lay(k, win, st["trim"])                  # sill
                if detail and 1 <= lvl <= win_h and residential and win_w <= 2 and not st.get("plain"):
                    lay(k, wall & ~win & ~near_corner & ~corner & _shift_any(win) & ~door & ~door_frame, V.SHUTTER)
        if k < (4 if hall else 3):
            lay(k, door, AIR)
            if detail:
                lay(k, door_frame, st["trim"])
    # parapet or roof (the cell above the roof slab)
    zr = gz - H - 1
    if st.get("timber"):
        # half-timbering: dark posts in the upper floors' plaster
        posts = wall & (((np.floor(param) + phase) % 3) == 0)
        for k in range(STOREY, H - 1):
            if k % STOREY != STOREY - 1:
                lay(k, posts, V.TIMBER, only_mat=st["wall"])
    eave1 = (e < 0) & (e >= -1.0)
    eave2 = (e < -1.0) & (e >= -2.0)
    tips = eave2 & (eu < -1.0) & (ev < -1.0)
    if roof == "pagoda":
        for s_ in range(1, floors):                          # an eave round every storey
            k = STOREY * s_ - 1
            lay(k, eave1 | eave2, st["roof"], only_air=True)
            lay(k + 1, tips, st["roof"], only_air=True)
    slope = {"gable": 0.9, "steep": 1.5}.get(roof, 0.9)
    if roof in ("pagoda", "spire"):
        _hip_roof(ctx, x0, y0, u, v, hu, hv, zr, st["roof"], 0.8 if roof == "pagoda" else 2.2,
                  2 if roof == "pagoda" else 0, st.get("finial", V.GOLD if roof == "pagoda" else V.METAL))
    elif pitched:
        ridge_u = wx >= wy                                   # the ridge runs along the long side
        _gable_roof(ctx, x0, y0, u, v, hu, hv, zr, st["roof"], inside, ridge_u, slope)
        if detail:
            # a chimney on the ridge, part way along it, one block above it
            if abs(np.cos(theta)) < 0.5:                     # a quarter turn swaps the local axes
                du, dv = (round(hu * 0.45), 0) if ridge_u else (0, round(hv * 0.45))
                ix, iy = int(cx - dv), int(cy + du)
            else:
                ix = int(cx + (round(hu * 0.45) if ridge_u else 0))
                iy = int(cy + (0 if ridge_u else round(hv * 0.45)))
            top = zr - int(np.floor((min(hu, hv) + 0.4) * slope)) - 1
            for z in range(max(1, top), zr + 1):
                w.put(ix, iy, z, V.BRICK)
    elif zr >= 1:
        para = inside & (e < 1.0)
        if st.get("crenel"):                                 # battlements
            para = para & (((np.floor(param).astype(int)) % 2 == 0) | corner)
        lay(H, para, st["trim"] if not st.get("crenel") else st["wall"])
        if dome:
            rad = max(2.0, min(hu, hv) - 2.5)
            w.ball(cx, cy, zr + 1, rad, st.get("dome", V.GOLD), rz=rad * 1.05)
            for dz in range(1, 4):
                w.put(int(cx), int(cy), int(zr + 1 - rad - dz), V.GOLD)
        if detail:
            lay(H - 1, out1, st["trim"], only_air=True)      # cornice
    # the door's canopy, or a shop's awning and sign
    if detail and not hall and roof != "spire":
        if shop:
            stripes = front & (ev < 0) & (ev >= -2.0) & (eu > 0.5)
            alt = (np.floor(u).astype(int) % 2) == 0
            lay(3, stripes & alt, awning, only_air=True)
            lay(3, stripes & ~alt, V.WHITE, only_air=True)
            if floors >= 2:
                lay(STOREY, wall & front & (np.abs(u) < hu - 2.0), awning)
        else:
            lay(3, front & (ev < 0) & (ev >= -1.5) & (np.abs(u - door_u) < dw + 1.0), st["trim"], only_air=True)
    # balconies on the flats
    if detail and not pitched and not hall and floors >= 3:
        spots = [0.0] if wx < 13 else [-float(round(hu * 0.5)), float(round(hu * 0.5))]
        for sidx in range(1, floors):
            if rng.random() < 0.25:
                continue
            for bu in spots:
                k = STOREY * sidx
                slab = front & (ev < 0) & (ev >= -2.0) & (np.abs(u - bu) < 1.6)
                lay(k - 1, slab, V.CONCRETE, only_air=True)
                rail = front & (((ev < -1.0) & (ev >= -2.0) & (np.abs(u - bu) < 1.6)) |
                                ((ev < 0) & (ev >= -2.0) & (np.abs(u - bu) >= 1.0) & (np.abs(u - bu) < 1.6)))
                lay(k, rail, V.METAL, only_air=True)
                opening = wall & front & (np.abs(u - bu) < 0.6)
                for kk in (k, k + 1, k + 2):
                    lay(kk, opening, AIR)
    # inside: stairs (up through a flat roof too), a partition, furniture
    lane = np.zeros(inside.shape, bool)
    hatch = None
    if not hall and (floors > 1 or (not pitched and wx >= 9 and detail)):
        lane, hatch = _stairs(ctx, x0, y0, u, v, hu, hv, interior, gz, floors, door_v,
                              to_roof=(not pitched and detail and not dome))
    if partition and min(wx, wy) >= 9 and not hall:
        _partition(ctx, x0, y0, u, v, hu, hv, interior & ~lane & ~_shift_any(lane), gz, floors, wx >= wy)
    if detail and not hall:
        _furnish(ctx, x0, y0, u, interior, e, lane, front, door_u, gz, floors, rng, residential)
    if detail and not pitched and not dome and zr >= 6:
        _roof_kit(ctx, x0, y0, interior, e, hatch, zr, floors, rng)
    if decay > 0.05:
        _ruin(ctx, cx, cy, hu, hv, gz, H, inside, wall, x0, y0, decay, pitched)
    return (x0, x1, y0, y1)


def _furnish(ctx, x0, y0, u, interior, e, lane, front, door_u, gz, floors, rng, residential):
    """a few pieces of furniture on every storey: cupboards against the walls, a table"""
    w = ctx.w
    keep_clear = lane | _shift_any(lane) | (front & (np.abs(u - door_u) < 2.5))
    wallside = np.argwhere(interior & (e < 2.0) & ~keep_clear)
    middle = np.argwhere(interior & (e >= 2.5) & ~keep_clear)
    for s in range(floors):
        z = gz - 1 - STOREY * s
        for _ in range(int(rng.integers(2, 5))):
            if not len(wallside):
                break
            ix, iy = wallside[int(rng.integers(len(wallside)))]
            w.put_if_air(x0 + ix, y0 + iy, z, V.WOOD_DARK)
            if rng.random() < 0.4:
                w.put_if_air(x0 + ix, y0 + iy, z - 1, V.WOOD)          # a shelf on top
        if len(middle) and rng.random() < 0.7:
            ix, iy = middle[int(rng.integers(len(middle)))]
            w.put_if_air(x0 + ix, y0 + iy, z, V.WOOD if residential else V.METAL)


def _roof_kit(ctx, x0, y0, interior, e, hatch, zr, floors, rng):
    """the things on a flat roof: a rail round the stair hatch, air conditioners,
    a water tank on legs, an antenna"""
    w = ctx.w
    busy = np.zeros(interior.shape, bool)
    if hatch is not None and hatch.any():
        ring = _shift_any(hatch) & ~hatch & interior
        # leave the end the stair arrives at open, so you can step off it: the top
        # step is the wood cell set into the roof slab
        for ix, iy in np.argwhere(ring):
            if w.get(x0 + ix, y0 + iy, zr + 1) == V.WOOD:
                continue
            w.put_if_air(x0 + ix, y0 + iy, zr, V.METAL)
        busy = _shift_any(_shift_any(hatch | ring))
    spots = np.argwhere(interior & (e >= 2.0) & ~busy)
    if not len(spots):
        return
    for _ in range(int(rng.integers(1, 4))):
        ix, iy = spots[int(rng.integers(len(spots)))]
        for dx in (0, 1):
            w.put_if_air(x0 + ix + dx, y0 + iy, zr, V.METAL)
    if floors >= 4 and rng.random() < 0.6:
        ix, iy = spots[int(rng.integers(len(spots)))]
        X, Y = x0 + ix, y0 + iy
        for dx in (-1, 1):
            for dy in (-1, 1):
                w.put_if_air(X + dx, Y + dy, zr, V.METAL)
        for dz in (1, 2, 3):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    w.put_if_air(X + dx, Y + dy, zr - dz, V.WOOD_DARK)
    if rng.random() < 0.35:
        ix, iy = spots[int(rng.integers(len(spots)))]
        for dz in range(0, 5):
            w.put_if_air(x0 + ix, y0 + iy, zr - dz, V.METAL)


def _hip_roof(ctx, x0, y0, u, v, hu, hv, ztop, mat, slope, eave, finial):
    """a hipped roof (all four sides slope): a pagoda's with wide eaves whose
    corners turn up, or a spire's tall pyramid; a finial on its top"""
    w = ctx.w
    eu, ev = hu + 0.4 - np.abs(u), hv + 0.4 - np.abs(v)
    e = np.minimum(eu, ev)
    rise = np.floor(np.clip(e, 0, None) * slope)
    over = e >= -eave - 0.4
    best = None
    for ix, iy in np.argwhere(over):
        X, Y = x0 + ix, y0 + iy
        if not (0 <= X < ctx.S and 0 <= Y < ctx.S):
            continue
        if e[ix, iy] < 0:
            z = ztop + 1                                     # the eave, level with the walls' top
            w.put_if_air(X, Y, z, mat)
            if eu[ix, iy] < -1.0 and ev[ix, iy] < -1.0:
                w.put_if_air(X, Y, z - 1, mat)               # the corner turns up
            continue
        z = int(ztop - rise[ix, iy])
        for zz in range(max(1, z), ztop + 1):
            w.put_if_air(X, Y, zz, mat)
        if best is None or z < best[2] or (z == best[2] and abs(u[ix, iy]) + abs(v[ix, iy]) < best[3]):
            best = (X, Y, z, abs(u[ix, iy]) + abs(v[ix, iy]))
    if best:
        for dz in (1, 2):
            w.put(best[0], best[1], best[2] - dz, finial)


def _gable_roof(ctx, x0, y0, u, v, hu, hv, ztop, mat, inside, ridge_along_u, slope=0.9):
    """a pitched roof one cell wider than the walls, solid under its surface"""
    w = ctx.w
    hs = (hv if ridge_along_u else hu) + 0.4
    across = np.abs(v) if ridge_along_u else np.abs(u)
    rise = np.floor(np.clip(hs - across, 0, None) * slope)
    over = (np.minimum(hu + 1.0 - np.abs(u), hv + 1.0 - np.abs(v)) >= 0)
    nx, ny = u.shape
    for ix in range(nx):
        X = x0 + ix
        if not (0 <= X < ctx.S):
            continue
        for iy in range(ny):
            if not over[ix, iy]:
                continue
            Y = y0 + iy
            if not (0 <= Y < ctx.S):
                continue
            z = int(ztop - rise[ix, iy])
            if z >= 1:
                w.mat[X, Y, z] = mat
                for zz in range(z + 1, ztop + 2):
                    if zz < V.WATER_Z and w.mat[X, Y, zz] == AIR and (zz <= z + 1 or inside[ix, iy]):
                        w.mat[X, Y, zz] = mat


def _stairs(ctx, x0, y0, u, v, hu, hv, interior, gz, floors, door_v, to_roof=False):
    """a straight 4 step stair along the wall opposite the door for every storey
    (and up through the roof when to_roof), the flights alternating direction so
    the next one starts where you can stand; the slab above the lower three
    steps is opened. Returns (the stair's lane, the hatch through the roof or None)."""
    w = ctx.w
    vc = -door_v * (hv - 3.0)
    sel = interior & (np.abs(v - vc) < 1.0)
    hatch = None
    if not sel.any():
        return sel, hatch
    us = u[sel]
    umin, umax = float(us.min()), float(us.max())
    run = STOREY                                           # one block up a step, a storey a flight
    if umax - umin < run:
        return np.zeros_like(sel), hatch
    flights = floors if to_roof else floors - 1
    for s in range(flights):
        d = 1 if s % 2 == 0 else -1
        ustart = umin if d > 0 else umax
        for i in range(run):
            m = sel & (np.abs(u - (ustart + d * i)) < 0.5)
            zz = gz - 1 - (STOREY * s) - i
            for ix, iy in np.argwhere(m):
                X, Y = x0 + ix, y0 + iy
                # a solid step down to the storey's floor (gz - STOREY * s is the floor's
                # cell): steps touching only by an edge would hang in the air
                for zf in range(zz, gz - STOREY * s):
                    w.put(X, Y, zf, V.WOOD)
                for hz in range(1, 5):                     # headroom above the step
                    w.put(X, Y, zz - hz, AIR)
        lo, hi = (ustart - 0.5, ustart + run - 1.5) if d > 0 else (ustart - run + 1.5, ustart + 0.5)
        hole = sel & (u >= lo) & (u <= hi)
        zslab = gz - 1 - (STOREY * s + STOREY - 1)
        for ix, iy in np.argwhere(hole):
            w.put(x0 + ix, y0 + iy, zslab, AIR)
        if s == floors - 1:
            hatch = hole
    return sel, hatch


def _partition(ctx, x0, y0, u, v, hu, hv, interior, gz, floors, split_u):
    """an inner wall with a doorway, each storey"""
    w = ctx.w
    c = u if split_u else v
    line = interior & (np.abs(c - 0.5) < 0.5)
    door = np.abs((v if split_u else u) - 1.0) < 1.3
    for k in range(STOREY * floors - 1):
        if k % STOREY == STOREY - 1:
            continue
        z = gz - 1 - k
        m = line & ~(door & (k % STOREY < 3))
        for ix, iy in np.argwhere(m):
            w.put_if_air(x0 + ix, y0 + iy, z, V.PLASTER)


def _ruin(ctx, cx, cy, hu, hv, gz, H, inside, wall, x0, y0, decay, pitched):
    w = ctx.w
    rng = ctx.rng
    n = 1 + int(decay * 6)
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        rr = rng.uniform(0, 1) * max(hu, hv)
        px = cx + np.cos(ang) * rr * 0.9
        py = cy + np.sin(ang) * rr * 0.9
        pz = gz - 1 - rng.uniform(0.2, 0.9) * (H - 1)
        r = rng.uniform(1.6, 2.6 + 2.6 * decay)
        w.ball(px, py, pz, r, AIR, rz=r * 0.9)
    # the roof: the more decay the more of it is gone
    if decay > 0.35:
        for _ in range(int(2 + decay * 5)):
            px = cx + rng.uniform(-hu, hu) * 0.8
            py = cy + rng.uniform(-hv, hv) * 0.8
            r = rng.uniform(2.5, 3.5 + 4.0 * decay)
            w.ball(px, py, gz - H + 1, r, AIR, rz=3.5)
    # moss and rubble
    nx, ny = inside.shape
    cx0, cx1 = max(0, x0), min(ctx.S, x0 + nx)
    cy0, cy1 = max(0, y0), min(ctx.S, y0 + ny)
    sub = w.mat[cx0:cx1, cy0:cy1, max(0, gz - H - 3):gz]
    xs, ys, zs = np.nonzero(sub > 0)
    if len(xs):
        r = hash3(xs + cx0, ys + cy0, zs, ctx.seed + 7)
        pick = r < 0.18 * decay
        sub[xs[pick], ys[pick], zs[pick]] = V.MOSS
    for _ in range(int(6 + 24 * decay)):
        px = int(cx + rng.uniform(-hu - 2, hu + 2))
        py = int(cy + rng.uniform(-hv - 2, hv + 2))
        for dz in range(int(rng.integers(1, 3))):
            w.put_if_air(px, py, gz - 1 - dz, V.RUBBLE)


def garage(ctx, cx, cy, wx, wy, theta, gz, style="concrete", decay=0.0, underground=True):
    """a drive-in garage: a wide shutter wall, pillars inside and a ramp down to
    an underground car park. Returns the bounding box."""
    w = ctx.w
    st = STYLES[style]
    cx, cy = snap(cx, cy, wx, wy, theta)
    x0, x1, y0, y1, u, v = frame(cx, cy, wx, wy, theta)
    if x0 < 2 or y0 < 2 or x1 > ctx.S - 2 or y1 > ctx.S - 2:
        return None
    hu, hv = (wx - 1) / 2.0 + 0.5, (wy - 1) / 2.0 + 0.5
    eu, ev = hu - np.abs(u), hv - np.abs(v)
    e = np.minimum(eu, ev)
    inside = e >= 0
    wall = inside & (e < (1.0 if abs(np.sin(2 * theta)) < 0.12 else 1.4))
    apron = np.minimum(hu + 1.5 - np.abs(u), hv + 1.5 - np.abs(v)) >= 0
    level_ground(ctx, x0, x1, y0, y1, apron, gz, V.CONCRETE)
    cl = ctx.claim[max(0, x0):min(ctx.S, x1), max(0, y0):min(ctx.S, y1)]
    cl[apron[max(0, x0) - x0:min(ctx.S, x1) - x0, max(0, y0) - y0:min(ctx.S, y1) - y0]] = 3
    H = 6
    front = wall & (v > 0) & (ev < 1.5) & (eu >= 1.5)           # the open front: shutter openings
    opening = front & (np.abs(u) < hu - 2.5) & (((np.floor(u) + 100) % 7) < 5)
    pillar = inside & ~wall & (((np.floor(u) + 100) % 6) == 0) & (((np.floor(v) + 100) % 6) == 0)
    # the underground car park below: floor at gz+8, ceiling gz+3
    ramp_lane = inside & (np.abs(u) < 2.2) & (v < 0)
    for k in range(H):
        z = gz - 1 - k
        if z < 1:
            break
        place = wall.copy()
        val = np.full(inside.shape, st["wall"], np.uint8)
        if k < 3:
            val[opening] = AIR
        elif k == 3:
            val[opening] = V.METAL                 # the roller shutters, rolled most of the way up
        elif k == 4:
            val[opening] = V.AWNING_BLUE           # a painted band over the bays
        if k < 5:
            val[pillar] = V.CONCRETE
            place |= pillar
        if k == H - 1:
            place = inside.copy()
            val[:] = st["roof"]
        cx0, cx1, cy0, cy1 = clip_bbox(ctx.S, x0, x1, y0, y1)
        p = place[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        vv = val[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        w.mat[cx0:cx1, cy0:cy1, z][p] = vv[p]
    box = (x0, x1, y0, y1)
    if underground and gz + 9 < V.WATER_Z - 1:
            # the underground floor: cut a hall, leave pillars, add a ramp from the ground floor
        hall = (np.minimum(hu - 2.0 - np.abs(u), hv - 2.0 - np.abs(v)) >= 0)
        cx0, cx1, cy0, cy1 = clip_bbox(ctx.S, x0, x1, y0, y1)
        hm = hall[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        pil = pillar[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        for z in range(gz + 3, gz + 8):
            sub = w.mat[cx0:cx1, cy0:cy1, z]
            sub[hm & ~pil] = AIR
        w.mat[cx0:cx1, cy0:cy1, gz + 8][hm] = V.CONCRETE
        # painted bays on the car park floor
        uu = u[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        vb = v[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        bays = hm & ((np.floor(uu).astype(int) % 3) == 0) & (np.abs(vb) > 1.5)
        w.mat[cx0:cx1, cy0:cy1, gz + 8][bays] = V.WHITE
        # ramp: a lane in the ground floor from z = gz down to gz + 8 over 16 cells (1 in 2)
        lane = ramp_lane[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        vv = v[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
        vmin = float(-hv + 3)
        for i in range(0, 17):
            seg = lane & (np.floor(vv - vmin) == i)
            drop = i // 2
            floor_z = gz + 1 + drop
            for dz in range(floor_z - 4, floor_z):
                sub = w.mat[cx0:cx1, cy0:cy1, dz]
                sub[seg] = AIR
            # the ramp is solid down to the car park's floor: a ramp slab over the
            # hall would hang in the air
            for zs in range(floor_z, gz + 9):
                w.mat[cx0:cx1, cy0:cy1, zs][seg] = V.CONCRETE
        # headroom through the ground floor slab where the ramp leaves it
    if decay > 0.05:
        _ruin(ctx, cx, cy, hu, hv, gz, H, inside, wall, x0, y0, decay, False)
    return box


def tower(ctx, cx, cy, r, gz, height, mat_wall=V.CONCRETE, top=V.METAL, decay=0.0):
    """a round tower with a spiral stair-less shaft: used for silos and watch towers"""
    w = ctx.w
    for k in range(height):
        z = gz - 1 - k
        if z < 1:
            break
        ring = []
        for ix in range(int(cx - r - 1), int(cx + r + 2)):
            for iy in range(int(cy - r - 1), int(cy + r + 2)):
                d = np.hypot(ix - cx, iy - cy)
                if r - 1.0 < d <= r:
                    ring.append((ix, iy))
        for ix, iy in ring:
            w.put(ix, iy, z, mat_wall)
    for ix in range(int(cx - r), int(cx + r + 1)):
        for iy in range(int(cy - r), int(cy + r + 1)):
            if np.hypot(ix - cx, iy - cy) <= r:
                w.put(ix, iy, gz - height, top)
                w.put(ix, iy, gz, V.CONCRETE)


def watchtower(ctx, cx, cy, gz, h=11, mat=V.WOOD_DARK, floor=V.WOOD):
    """four legs, a platform and a stair up one side"""
    w = ctx.w
    for dx in (-2, 2):
        for dy in (-2, 2):
            for k in range(h):
                w.put(cx + dx, cy + dy, gz - 1 - k, mat)
            for z in range(gz, V.WATER_Z):                   # on a slope a leg goes on down to the ground
                if w.get(cx + dx, cy + dy, z) != AIR:
                    break
                w.put(cx + dx, cy + dy, z, mat)
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            w.put(cx + dx, cy + dy, gz - h, floor)
            if max(abs(dx), abs(dy)) == 3:
                w.put(cx + dx, cy + dy, gz - h - 1, mat)
    # a stair spiralling up the outside of the legs: one block higher per cell of the ring
    ring = [(3, y) for y in range(-3, 4)] + [(x, 3) for x in range(2, -4, -1)] + [(-3, y) for y in range(2, -4, -1)]
    for i in range(min(h, len(ring))):
        dx, dy = ring[i]
        for k in range(i + 1):                           # a solid column up to the tread
            w.put(cx + dx, cy + dy, gz - 1 - k, floor)
    # two posts from the platform up to the roof (they stand on the platform: a gap
    # between them would leave the roof floating)
    for k in range(4):
        for dx in (-2, 0, 2):
            w.put(cx + dx, cy, gz - h - 1 - k, mat if abs(dx) == 2 else AIR)
    # a small roof
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            w.put(cx + dx, cy + dy, gz - h - 5, V.ROOF_RED)


_OFFS = {}


def _ball(r, squash):
    key = (round(r * 4), squash)
    if key not in _OFFS:
        R = int(np.ceil(r))
        g = np.arange(-R, R + 1)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        m = (X / r) ** 2 + (Y / r) ** 2 + (Z / (r * squash)) ** 2 <= 1.0
        _OFFS[key] = np.stack([X[m], Y[m], Z[m]], axis=1)
    return _OFFS[key]


def leaves(ctx, cx, cy, cz, r, mat, rng, keep=0.6, squash=0.8):
    """a loose clump of leaves: a ball with holes in it, so light and the sky
    show through and the crown reads as foliage on branches, not a solid blob"""
    o = _ball(r, squash)
    kept = o[rng.random(len(o)) < keep]
    # keep only what is joined face to face to the centre (the branch's tip): a
    # leaf touching nothing but a corner would float, and fall at the first shot
    cells = set(map(tuple, kept.tolist()))
    cells.add((0, 0, 0))
    reached = {(0, 0, 0)}
    todo = [(0, 0, 0)]
    while todo:
        a, b, c = todo.pop()
        for n in ((a + 1, b, c), (a - 1, b, c), (a, b + 1, c), (a, b - 1, c), (a, b, c + 1), (a, b, c - 1)):
            if n in cells and n not in reached:
                reached.add(n)
                todo.append(n)
    P = np.array(sorted(reached), dtype=np.int64) + np.array([cx, cy, cz])
    S = ctx.S
    ok = (P[:, 0] >= 0) & (P[:, 0] < S) & (P[:, 1] >= 0) & (P[:, 1] < S) & (P[:, 2] >= 1) & (P[:, 2] < V.WATER_Z)
    P = P[ok]
    m = ctx.w.mat
    P = P[m[P[:, 0], P[:, 1], P[:, 2]] == AIR]
    m[P[:, 0], P[:, 1], P[:, 2]] = mat


def path6(points):
    """the cells of a polyline of integer points, with a cell inserted wherever two
    in a row touch only by an edge or a corner: every cell shares a face with the
    next, so a branch is one solid piece"""
    out = [tuple(points[0])]
    for q in points[1:]:
        q = tuple(q)
        cur = list(out[-1])
        for axis in range(3):
            if cur[axis] != q[axis]:
                cur[axis] = q[axis]
                if tuple(cur) != out[-1]:
                    out.append(tuple(cur))
    return out


def limb(ctx, x, y, z, dx, dy, dz, n, mat):
    """a branch: n steps from (x, y, z) along (dx, dy, dz) (dz < 0 is up), face
    connected from the trunk to the tip; returns the tip"""
    pts = [(x + int(round(dx * t)), y + int(round(dy * t)), z + int(round(dz * t))) for t in range(n + 1)]
    cells = path6(pts)
    for c in cells[1:]:
        ctx.w.put_if_air(c[0], c[1], c[2], mat)
    return cells[-1]


def tree(ctx, x, y, gz, kind, rng):
    w = ctx.w
    if kind == "pine":
        h = int(rng.integers(9, 15))
        for k in range(h + 1):
            w.put_if_air(x, y, gz - 1 - k, V.TRUNK)
        for k in range(3, h, 2):
            reach = max(1, int(round((h - k) * 0.38 + 0.8)))
            nb = 8 if reach > 2 else 5
            off = (k % 4) * 0.5
            for j in range(nb):
                a = off + j * 2 * np.pi / nb
                ca, sa = np.cos(a), np.sin(a)
                # the spoke, drooping one block after its first, face connected to the trunk
                pts = [(x + int(round(ca * t)), y + int(round(sa * t)), gz - 1 - k + (1 if t >= 2 else 0))
                       for t in range(reach + 1)]
                side = (0, 1) if abs(ca) >= abs(sa) else (1, 0)    # beside the spoke, on an axis
                for i, (px, py, pz) in enumerate(path6(pts)):
                    if i == 0:
                        continue
                    w.put_if_air(px, py, pz, V.PINE)
                    if i >= 2 and rng.random() < 0.8:               # needles beside the branch
                        sgn = 1 if rng.random() < 0.5 else -1
                        w.put_if_air(px + side[0] * sgn, py + side[1] * sgn, pz, V.PINE)
        w.put_if_air(x, y, gz - 2 - h, V.PINE)
        w.put_if_air(x, y, gz - 3 - h, V.PINE)
    elif kind == "bamboo":
        # a clump of thin canes, a few leaves near each top
        for _ in range(int(rng.integers(2, 5))):
            bx, by = x + int(rng.integers(-1, 2)), y + int(rng.integers(-1, 2))
            h = int(rng.integers(6, 12))
            if w.get(bx, by, gz) == AIR:
                continue
            for k in range(h):
                w.put_if_air(bx, by, gz - 1 - k, V.BAMBOO)
            for k in range(h - 3, h + 1):
                dx, dy = ((1, 0), (-1, 0), (0, 1), (0, -1))[int(rng.integers(4))]
                if w.get(bx, by, gz - 1 - min(k, h - 1)) == V.BAMBOO:
                    w.put_if_air(bx + dx, by + dy, gz - 1 - min(k, h - 1), V.LEAF2)
    elif kind == "cypress":
        # a tall narrow flame of dark green
        h = int(rng.integers(8, 13))
        for k in range(h):
            w.put_if_air(x, y, gz - 1 - k, V.TRUNK if k < 2 else V.CYPRESS)
        for k in range(2, h - 1):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                w.put_if_air(x + dx, y + dy, gz - 1 - k, V.CYPRESS)
        for k in range(3, h - 4):
            for dx, dy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                if rng.random() < 0.6:
                    w.put_if_air(x + dx, y + dy, gz - 1 - k, V.CYPRESS)
    elif kind in ("oak", "autumn", "street", "cherry", "jungle", "olive"):
        mat = {"autumn": V.AUTUMN, "cherry": V.BLOSSOM, "jungle": V.JUNGLE, "olive": V.OLIVE}.get(
            kind, V.LEAF if rng.random() < 0.5 else V.LEAF2)
        small = kind in ("street", "olive")
        h = int(rng.integers(3, 5)) if small else (int(rng.integers(9, 14)) if kind == "jungle" else int(rng.integers(6, 10)))
        for k in range(h):
            w.put_if_air(x, y, gz - 1 - k, V.TRUNK)
        if not small:                                       # a flared foot
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if rng.random() < 0.5:
                    w.put_if_air(x + dx, y + dy, gz - 1, V.TRUNK)
        nb = int(rng.integers(3, 5)) if small else int(rng.integers(4, 7))
        base = rng.uniform(0, 2 * np.pi)
        for j in range(nb):
            a = base + j * 2 * np.pi / nb + rng.uniform(-0.4, 0.4)
            ca, sa = np.cos(a), np.sin(a)
            k0 = int(h * rng.uniform(0.5, 0.9))
            L = int(rng.integers(2, 3)) if small else int(rng.integers(3, 6))
            rise = -rng.uniform(0.45, 1.0)
            ex, ey, ez = limb(ctx, x, y, gz - 1 - k0, ca, sa, rise, L, V.TRUNK)
            leaves(ctx, ex, ey, ez, rng.uniform(1.5, 2.0) if small else rng.uniform(2.3, 3.1), mat, rng, 0.7)
        leaves(ctx, x, y, gz - 1 - h, 1.8 if small else 3.0, mat, rng, 0.72)
    elif kind == "palm":
        h = int(rng.integers(7, 11))
        lean = rng.integers(-1, 2)
        for k in range(h):
            w.put_if_air(x + (lean if k > h // 2 else 0), y, gz - 1 - k, V.TRUNK)
            if lean and k == h // 2:                          # where the trunk leans, both cells: one piece
                w.put_if_air(x + lean, y, gz - 1 - k, V.TRUNK)
        tx, tz = x + lean, gz - 1 - h
        w.put_if_air(tx, y, tz, V.LEAF2)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            limb(ctx, tx, y, tz, dx, dy, 0.5, 3, V.LEAF2)          # a frond, drooping at its end
    elif kind == "cactus":
        h = int(rng.integers(3, 6))
        for k in range(h):
            w.put_if_air(x, y, gz - 1 - k, V.CACTUS)
        if h > 3 and rng.random() < 0.7:
            side = int(rng.choice([-1, 1]))
            w.put_if_air(x + side, y, gz - 3, V.CACTUS)
            w.put_if_air(x + side, y, gz - 4, V.CACTUS)
    elif kind == "dead":
        h = int(rng.integers(5, 9))
        for k in range(h):
            w.put_if_air(x, y, gz - 1 - k, V.DEADWOOD)
        for j in range(int(rng.integers(2, 4))):
            a = rng.uniform(0, 2 * np.pi)
            limb(ctx, x, y, gz - h + int(rng.integers(0, 3)), np.cos(a), np.sin(a), -0.6, int(rng.integers(2, 4)), V.DEADWOOD)
    elif kind == "bush":
        leaves(ctx, x, y, gz - 1, rng.uniform(1.3, 1.9), V.LEAF2, rng, 0.65, 0.7)
    elif kind == "reed":
        for k in range(int(rng.integers(2, 4))):
            w.put_if_air(x, y, gz - 1 - k, V.GRASS_DRY)
