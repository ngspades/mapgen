"""The sky's buildings: skyscrapers with helipads and the game's name on them, and
a giant colosseum. They need a map taller than the classic 64 layers (`--height
128`): the land keeps its place counted from the bottom and the extra layers are
air above it, which is where these stand.

Like everything else here they are joined face to face, so nothing falls when a
block near it is shot away; the settling pass removes anything that was not.
"""

import numpy as np

from . import structures as ST
from . import voxels as V

AIR = V.AIR
STOREY = ST.STOREY
NAME = "NGSPADES"

# a 5 x 7 face for the letters of the sign (and the H of a helipad)
FONT = {
    "N": ("X...X", "XX..X", "X.X.X", "X..XX", "X...X", "X...X", "X...X"),
    "G": (".XXX.", "X...X", "X....", "X.XXX", "X...X", "X...X", ".XXX."),
    "S": (".XXXX", "X....", "X....", ".XXX.", "....X", "....X", "XXXX."),
    "P": ("XXXX.", "X...X", "X...X", "XXXX.", "X....", "X....", "X...."),
    "A": (".XXX.", "X...X", "X...X", "XXXXX", "X...X", "X...X", "X...X"),
    "D": ("XXXX.", "X...X", "X...X", "X...X", "X...X", "X...X", "XXXX."),
    "E": ("XXXXX", "X....", "X....", "XXXX.", "X....", "X....", "XXXXX"),
}

TOWER_STYLES = {
    "glass": dict(wall=V.GLASS, roof=V.ROOF_GRAY, trim=V.METAL, base=V.ROCK_DARK, plain=True),
    "steel": dict(wall=V.METAL, roof=V.ROOF_GRAY, trim=V.WHITE, base=V.ROCK_DARK, plain=True),
    "stone": dict(wall=V.CONCRETE, roof=V.ROOF_GRAY, trim=V.WHITE, base=V.ROCK_DARK),
    "hq": dict(wall=V.WHITE, roof=V.ROOF_GRAY, trim=V.METAL, base=V.ROCK_DARK, plain=True),
}


def room_floors(gz):
    """how many storeys fit over ground at z = gz, with some sky left over the roof"""
    return max(0, (gz - 14) // STOREY)


def _text_cells(text, scale=1):
    """the cells of a line of text as (column, row) from its top left, and its width"""
    cells = []
    col = 0
    for ch in text:
        g = FONT[ch]
        for r, row in enumerate(g):
            for c, v in enumerate(row):
                if v == "X":
                    for sy in range(scale):
                        for sx in range(scale):
                            cells.append((col + c * scale + sx, r * scale + sy))
        col += (5 + 1) * scale
    return cells, col - scale


def helipad(ctx, cx, cy, zroof, r):
    """a landing pad on a flat roof: a dark disc, a yellow ring, a white H, four
    lights. Everything standing on the disc (air conditioners, an antenna) goes."""
    w = ctx.w
    cx, cy = int(round(cx)), int(round(cy))
    lights = []
    for dx in range(-int(r) - 1, int(r) + 2):
        for dy in range(-int(r) - 1, int(r) + 2):
            d = float(np.hypot(dx, dy))
            if d > r:
                continue
            x, y = cx + dx, cy + dy
            for z in range(zroof - 12, zroof):
                w.put(x, y, z, AIR)
            m = V.ASPHALT
            if d > r - 1.6:
                m = V.ROAD_LINE
            elif (abs(dy) <= 5 and abs(dx) in (2, 3)) or (abs(dy) <= 1 and abs(dx) <= 3):
                m = V.WHITE
            w.put(x, y, zroof, m)
            if d > r - 1.0 and abs(dx) + abs(dy) in (int(r), int(r) + 1) and (dx == 0 or dy == 0):
                lights.append((x, y))
    for x, y in lights:
        w.put(x, y, zroof - 1, V.LAMP)


def _vertical_sign(ctx, face, wall, centre, z_top, text=NAME, mat=V.LAMP):
    """the letters one under the other on a wall: `face` is +y, -y, +x or -x (the way
    the wall looks), `wall` the cell row the wall is in, `centre` where the column sits
    along it; read left to right by someone standing in front of it"""
    w = ctx.w

    def put(off, z, m):
        if face == "+y":
            w.put(int(centre + off), int(wall), z, m)
        elif face == "-y":
            w.put(int(centre - off), int(wall), z, m)
        elif face == "+x":
            w.put(int(wall), int(centre - off), z, m)
        else:
            w.put(int(wall), int(centre + off), z, m)

    for z in range(z_top - 1, z_top + 8 * len(text)):          # a dark panel, so the letters read from far
        for off in range(-3, 4):
            put(off, z, V.RAIL)
    for i, ch in enumerate(text):
        for r, row in enumerate(FONT[ch]):
            for c, v in enumerate(row):
                if v != "X":
                    continue
                put(c - 2, z_top + i * 8 + r, mat)


def tower(ctx, cx, cy, gz, floors, style, wx=22, wy=22, door_v=1, decay=0.0, pad=0.0, sign=False):
    """a skyscraper: `floors` storeys, a helipad of radius `pad` on the roof (0 for
    none) and, with `sign`, the game's name down all four sides. Returns its box."""
    st = TOWER_STYLES.get(style, style) if isinstance(style, str) else style
    box = ST.building(ctx, cx, cy, wx, wy, 0.0, gz, floors, st, door_v=door_v, decay=decay, partition=True,
                      roof="flat", windows=True)
    if box is None:
        return None
    sx, sy = ST.snap(cx, cy, wx, wy, 0.0)
    H = STOREY * floors
    zroof = gz - H
    if pad and decay < 0.3:
        helipad(ctx, sx, sy + door_v * 3, zroof, pad)
    if sign and decay < 0.3 and floors * STOREY >= 76:
        hx, hy = (wx - 1) / 2.0, (wy - 1) / 2.0
        z_top = zroof + 8
        _vertical_sign(ctx, "+y", sy + hy, sx, z_top)
        _vertical_sign(ctx, "-y", sy - hy, sx, z_top)
        _vertical_sign(ctx, "+x", sx + hx, sy, z_top)
        _vertical_sign(ctx, "-x", sx - hx, sy, z_top)
    return box


def hq(ctx, cx, cy, gz, th):
    """the tallest tower, in the middle of the plaza: the helipad and the name on every side"""
    floors = min(17, room_floors(gz))
    if floors < 12:
        return None
    box = tower(ctx, cx, cy, gz, floors, "hq", wx=26, wy=26, door_v=1, pad=8.0, sign=True)
    return (floors, box) if box else None


# ---------------------------------------------------------------- the colosseum


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


SKIRT = 16            # blocks of embankment round the plateau the colosseum stands on


def _grade_skirt(w, x0, y0, rho, scale, gz):
    """blend the ground round the plateau into the land: over SKIRT blocks it moves
    from the plateau's level to the land's own, so no cliff stands round the foot"""
    d = (rho - 1.06) * scale
    for ix, iy in np.argwhere((d > 0) & (d < SKIRT)):
        x, y = x0 + int(ix), y0 + int(iy)
        col = w.mat[x, y]
        old = int(np.argmax(col > 0))
        if old >= V.WATER_Z - 1:
            continue
        t = float(d[ix, iy]) / SKIRT
        new = int(round(old * t + gz * (1.0 - t)))
        mat = int(col[old])
        if new > old:                                    # the ground comes down: cut
            col[old:new] = AIR
        elif new < old:                                  # the ground comes up: fill
            col[new:old] = V.DIRT
        col[new] = mat


def colosseum(ctx, cx, cy, gz, a=80, b=66, H=50, ruin=True, text=NAME):
    """an elliptical arena: sloped stands round a sand floor, an outer wall of three
    tiers of arches over a ring gallery, an attic with windows, the way in through
    eight tunnels. One side is ruined: its wall stops at a ragged edge, which
    is where the destruction is. `gz` is the arena floor; the stands rise to
    H - 4 against the outer wall. Returns the box, or None when it does not fit."""
    w = ctx.w
    S = ctx.S
    x0, x1 = int(cx - a - SKIRT - 6), int(cx + a + SKIRT + 7)
    y0, y1 = int(cy - b - SKIRT - 6), int(cy + b + SKIRT + 7)
    if x0 < 3 or y0 < 3 or x1 > S - 3 or y1 > S - 3 or gz - H - 4 < 1:
        return None
    X = np.arange(x0, x1, dtype=np.float32)[:, None]
    Y = np.arange(y0, y1, dtype=np.float32)[None, :]
    ux, uy = (X - cx) / a, (Y - cy) / b
    rho = np.hypot(ux, uy)
    ang = np.arctan2(uy, ux)
    per = 2.0 * np.pi * np.sqrt((a * a + b * b) / 2.0)
    n = max(16, int(per / 7.5) // 8 * 8)
    sect = (ang / (2.0 * np.pi) + 0.5) * n
    k = np.floor(sect).astype(np.int32)
    fr = (sect - k).astype(np.float32)
    RIN, RWALL = 0.42, 0.93
    # the stands climb a block for every block across (a touch less: a player walks up the seats)
    stand_h = np.floor(1 + 0.7 * np.clip(rho - RIN, 0, RWALL - RIN) * 0.5 * (a + b)).astype(np.int32)
    in_stands = (rho >= RIN) & (rho < RWALL)
    wall = (rho >= RWALL) & (rho <= 1.0)
    arena = rho < RIN
    # the ground: a flat floor, the sand inside and stone round the outside
    ST.level_ground(ctx, x0, x1, y0, y1, rho <= 1.06, gz, V.SANDSTONE_DARK)
    _grade_skirt(w, x0, y0, rho, 0.5 * (a + b), gz)
    sub = w.mat[x0:x1, y0:y1, gz]
    sub[arena] = V.SAND
    # one side is ruined: the wall's height there drops, ragged
    rng = ctx.rng
    ruin_dir = rng.uniform(-np.pi, np.pi)
    dang = np.abs(((ang - ruin_dir + np.pi) % (2 * np.pi)) - np.pi)
    wob = (rng.random((x1 - x0, y1 - y0)) * 5.0).astype(np.float32)
    ruined_h = (24 + 26 * _smooth((dang - 0.35) / 1.1) + wob - 2.5).astype(np.int32) if ruin else np.full(rho.shape, H, np.int32)
    ruined_h = np.minimum(ruined_h, H)
    top_h = np.where(wall, ruined_h, H)
    # arches: three tiers of 9 rows with the pier between sectors
    pier = (fr < 0.26) | (fr > 0.74)
    for z_rel in range(1, H + 1):
        z = gz - z_rel
        layer = w.mat[x0:x1, y0:y1, z]
        solid = np.zeros(rho.shape, bool)
        mat = np.zeros(rho.shape, np.uint8)
        # the stands, stepped, the top row of each lighter
        st = in_stands & (z_rel <= stand_h)
        solid |= st
        mat[st] = V.STONE
        mat[st & (z_rel == stand_h)] = V.SANDSTONE
        # the outer wall
        wl = wall & (z_rel <= top_h)
        tier = (z_rel - 1) // 11
        row = (z_rel - 1) % 11
        opening = np.zeros(rho.shape, bool)
        if tier <= 2:
            # an arch: 8 rows tall at the middle, a round head
            half = 0.25 - 0.10 * np.clip((row - 5) / 3.0, 0, 1)
            opening = (row <= (8 if tier < 2 else 5)) & (np.abs(fr - 0.5) < half)
        elif 38 <= z_rel <= 42:
            opening = np.abs(fr - 0.5) < 0.13
        wl = wl & ~opening
        solid |= wl
        mat[wl] = V.WHITEWASH if ((z_rel - 1) % 11 == 10 or z_rel == H) else V.SANDSTONE
        # a battlement on the top row
        if z_rel == H:
            gap = wall & ((k % 2) == 1)
            solid &= ~gap
        sel = solid & (layer == AIR)
        layer[sel] = mat[sel]
        # the ring gallery behind the arches, and the tunnels in from the arena
        carve = np.zeros(rho.shape, bool)
        if tier <= 1 and row <= 8:
            gal = (rho >= 0.86) & (rho < RWALL) & (z_rel + 3 <= stand_h)
            carve |= gal
        tun = ((k % (n // 8)) == 0) & (np.abs(fr - 0.5) < 0.30) & (rho >= RIN) & (rho < RWALL) & (z_rel <= 6)
        carve |= tun
        layer[carve & in_stands] = AIR
    # chalked on the arena floor: the name
    cells, width = _text_cells(text)
    ox, oy = int(cx - width // 2), int(cy - 3)
    for c, r in cells:
        w.put(ox + c, oy + r, gz, V.WHITE)
    ctx.claim[x0:x1, y0:y1][rho <= 1.12] = 3
    return (x0, x1, y0, y1)
