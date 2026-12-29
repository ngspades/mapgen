"""Voxel world: material grid, building helpers and the VXL writer.

`mat[x, y, z]` holds a material id per cell (0 = air). z grows downwards like
in Ace of Spades: z = 0 is the sky, z = WATER_Z (the last layer) the water plane (a column whose top
is WATER_Z is water).

The height is a setting (`set_height`): 64, the classic map, or more. The ground
and the water keep their place counted from the bottom, so a taller map is the
same land with more sky over it for tall buildings.
"""

import numpy as np

from .noise import fbm, hash3

DEPTH = 64
WATER_Z = 63
FULL = (1 << DEPTH) - 1


def set_height(h):
    """the map's height in layers (64 or a multiple of 64); call it before a World is made"""
    global DEPTH, WATER_Z, FULL
    if h < 64 or h % 64:
        raise ValueError("the map's height is 64 or a multiple of 64, not %r" % (h,))
    DEPTH, WATER_Z, FULL = h, h - 1, (1 << h) - 1

# ---------------------------------------------------------------- materials
NAMES = []
PAL = []
JIT = []


def _m(name, rgb, jit=7):
    NAMES.append(name)
    PAL.append(rgb)
    JIT.append(jit)
    return len(NAMES) - 1


AIR = _m("air", (0, 0, 0), 0)
DIRT = _m("dirt", (122, 92, 62))
GRASS = _m("grass", (96, 144, 62))
GRASS_LUSH = _m("grass_lush", (68, 124, 54))
GRASS_DRY = _m("grass_dry", (158, 152, 84))
SAND = _m("sand", (222, 204, 150))
DESERT_SAND = _m("desert_sand", (216, 168, 106), 9)
ROCK = _m("rock", (122, 120, 116), 9)
ROCK_DARK = _m("rock_dark", (88, 86, 90), 8)
SNOW = _m("snow", (240, 244, 250), 4)
MUD = _m("mud", (84, 88, 58))
WATER = _m("water", (44, 96, 138), 3)
ASPHALT = _m("asphalt", (62, 62, 66), 4)
ROAD_LINE = _m("road_line", (212, 192, 76), 2)
SIDEWALK = _m("sidewalk", (156, 154, 148), 5)
CONCRETE = _m("concrete", (136, 136, 130), 6)
BRICK = _m("brick", (154, 74, 54), 9)
BRICK_TAN = _m("brick_tan", (176, 132, 96), 8)
PLASTER = _m("plaster", (224, 218, 204), 4)
PLASTER_YEL = _m("plaster_yellow", (218, 194, 124), 4)
PLASTER_BLUE = _m("plaster_blue", (150, 176, 176), 4)
ROOF_RED = _m("roof_red", (146, 60, 46), 6)
ROOF_GRAY = _m("roof_gray", (92, 96, 104), 5)
ROOF_TERRA = _m("roof_terra", (192, 104, 62), 6)
WOOD = _m("wood", (146, 104, 62), 8)
WOOD_DARK = _m("wood_dark", (88, 64, 46), 7)
GLASS = _m("glass", (122, 172, 192), 4)
METAL = _m("metal", (104, 114, 122), 5)
MOSS = _m("moss", (72, 104, 54), 9)
RUBBLE = _m("rubble", (108, 102, 94), 12)
LEAF = _m("leaf", (62, 122, 50), 12)
LEAF2 = _m("leaf2", (84, 142, 52), 12)
PINE = _m("pine", (34, 88, 58), 10)
TRUNK = _m("trunk", (92, 64, 42), 8)
CACTUS = _m("cactus", (72, 124, 72), 6)
TILE = _m("tile", (196, 196, 186), 4)
GRAVEL = _m("gravel", (136, 130, 118), 10)
FARM = _m("farm", (112, 82, 52), 8)
FARM2 = _m("farm2", (156, 136, 62), 8)
BRIDGE = _m("bridge", (164, 158, 146), 6)
RAIL = _m("rail", (74, 74, 80), 4)
AUTUMN = _m("autumn", (196, 112, 44), 12)
DEADWOOD = _m("deadwood", (112, 102, 92), 8)
WHITE = _m("white", (228, 228, 224), 3)
CAVE_ROCK = _m("cave_rock", (98, 94, 92), 10)
CAVE_MOSS = _m("cave_moss", (64, 92, 70), 9)
LAMP = _m("lamp", (255, 226, 150), 2)
SHALLOW = _m("shallow", (52, 120, 150), 3)
AWNING_RED = _m("awning_red", (178, 54, 48), 3)
AWNING_GREEN = _m("awning_green", (52, 118, 82), 3)
AWNING_BLUE = _m("awning_blue", (52, 86, 152), 3)
SHUTTER = _m("shutter", (66, 104, 74), 4)
FLOOR_WOOD = _m("floor_wood", (164, 122, 78), 6)
DOOR = _m("door", (104, 66, 40), 4)
# ---- the themes' materials
SANDSTONE = _m("sandstone", (206, 172, 122), 7)
SANDSTONE_DARK = _m("sandstone_dark", (170, 132, 92), 8)
ADOBE = _m("adobe", (188, 146, 104), 7)
WHITEWASH = _m("whitewash", (236, 230, 216), 4)
PACKED_DIRT = _m("packed_dirt", (176, 146, 104), 7)
COBBLE = _m("cobble", (126, 122, 116), 13)
STONE = _m("stone", (150, 146, 136), 10)
TIMBER = _m("timber", (72, 52, 40), 5)
ROOF_SLATE = _m("roof_slate", (70, 78, 92), 6)
ROOF_JADE = _m("roof_jade", (60, 110, 100), 6)
LACQUER = _m("lacquer", (170, 46, 40), 4)
PAPER = _m("paper", (232, 226, 206), 3)
GOLD = _m("gold", (214, 176, 70), 5)
TEAL = _m("teal", (58, 142, 150), 5)
BAMBOO = _m("bamboo", (134, 162, 78), 8)
BLOSSOM = _m("blossom", (236, 170, 196), 10)
CYPRESS = _m("cypress", (38, 82, 50), 8)
JUNGLE = _m("jungle", (40, 112, 48), 12)
OLIVE = _m("olive", (124, 138, 96), 10)
PADDY = _m("paddy", (104, 156, 122), 5)
WHEAT = _m("wheat", (214, 184, 92), 9)
CORN = _m("corn", (126, 150, 62), 9)
VINE = _m("vine", (82, 118, 60), 9)
HAY = _m("hay", (222, 196, 110), 6)
SOAPSTONE = _m("soapstone", (214, 218, 208), 4)
GRANITE = _m("granite", (104, 98, 94), 10)
GRANITE_DARK = _m("granite_dark", (76, 72, 72), 9)
PINK = _m("pink", (226, 150, 160), 5)
ORANGE = _m("orange", (228, 140, 70), 5)
CYAN = _m("cyan", (90, 180, 200), 5)
LIME = _m("lime", (150, 200, 100), 5)

# leaves and stems: not ground (a player walks under them, no tree is planted on them)
PLANTS = (LEAF, LEAF2, PINE, AUTUMN, TRUNK, DEADWOOD, CACTUS, BAMBOO, BLOSSOM, CYPRESS, JUNGLE, OLIVE)
LEAVES = (LEAF, LEAF2, PINE, AUTUMN, CACTUS, BLOSSOM, CYPRESS, JUNGLE, OLIVE, BAMBOO)

PAL_ARR = np.array(PAL, np.float32)
JIT_ARR = np.array(JIT, np.float32)


class World:
    def __init__(self, size):
        self.size = size
        self.mat = np.zeros((size, size, DEPTH), np.uint8)

    # ---- bounds-safe writers (a structure may overhang the map edge)
    def put(self, x, y, z, m):
        if 0 <= x < self.size and 0 <= y < self.size and 0 <= z < WATER_Z:
            self.mat[x, y, z] = m

    def put_if_air(self, x, y, z, m):
        if 0 <= x < self.size and 0 <= y < self.size and 0 <= z < WATER_Z and self.mat[x, y, z] == AIR:
            self.mat[x, y, z] = m

    def get(self, x, y, z):
        if 0 <= x < self.size and 0 <= y < self.size and 0 <= z < DEPTH:
            return int(self.mat[x, y, z])
        return ROCK

    def box(self, x0, y0, z0, x1, y1, z1, m):
        """fill [x0,x1) x [y0,y1) x [z0,z1) (z0 is the upper side) with m"""
        S = self.size
        x0, x1 = max(0, x0), min(S, x1)
        y0, y1 = max(0, y0), min(S, y1)
        z0, z1 = max(0, z0), min(WATER_Z, z1)
        if x0 < x1 and y0 < y1 and z0 < z1:
            self.mat[x0:x1, y0:y1, z0:z1] = m

    def box_air_only(self, x0, y0, z0, x1, y1, z1, m):
        S = self.size
        x0, x1 = max(0, x0), min(S, x1)
        y0, y1 = max(0, y0), min(S, y1)
        z0, z1 = max(0, z0), min(WATER_Z, z1)
        if x0 < x1 and y0 < y1 and z0 < z1:
            sub = self.mat[x0:x1, y0:y1, z0:z1]
            sub[sub == AIR] = m

    def ball(self, cx, cy, cz, r, m, only_air=False, ry=None, rz=None):
        """an ellipsoid; ry / rz default to r"""
        ry = r if ry is None else ry
        rz = r if rz is None else rz
        S = self.size
        x0, x1 = max(0, int(cx - r - 1)), min(S, int(cx + r + 2))
        y0, y1 = max(0, int(cy - ry - 1)), min(S, int(cy + ry + 2))
        z0, z1 = max(0, int(cz - rz - 1)), min(WATER_Z, int(cz + rz + 2))
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            return
        xs = np.arange(x0, x1)[:, None, None] - cx
        ys = np.arange(y0, y1)[None, :, None] - cy
        zs = np.arange(z0, z1)[None, None, :] - cz
        inside = (xs / r) ** 2 + (ys / ry) ** 2 + (zs / rz) ** 2 <= 1.0
        sub = self.mat[x0:x1, y0:y1, z0:z1]
        if only_air:
            inside &= sub == AIR
        sub[inside] = m

    def carve_ball(self, cx, cy, cz, r, min_roof=0, top=None, ry=None, rz=None):
        """remove an ellipsoid of rock. With `top` (the surface z of every
        column) cells closer than min_roof to the surface stay."""
        ry = r if ry is None else ry
        rz = r if rz is None else rz
        S = self.size
        x0, x1 = max(0, int(cx - r - 1)), min(S, int(cx + r + 2))
        y0, y1 = max(0, int(cy - ry - 1)), min(S, int(cy + ry + 2))
        z0, z1 = max(1, int(cz - rz - 1)), min(WATER_Z - 1, int(cz + rz + 2))
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            return
        xs = np.arange(x0, x1)[:, None, None] - cx
        ys = np.arange(y0, y1)[None, :, None] - cy
        zs = np.arange(z0, z1)[None, None, :] - cz
        inside = (xs / r) ** 2 + (ys / ry) ** 2 + (zs / rz) ** 2 <= 1.0
        if top is not None:
            zz = np.arange(z0, z1)[None, None, :]
            inside &= zz >= top[x0:x1, y0:y1, None] + min_roof
        self.mat[x0:x1, y0:y1, z0:z1][inside] = AIR

    def top(self):
        """z of the highest solid cell of every column"""
        solid = self.mat > 0
        return np.argmax(solid, axis=2).astype(np.int16)

    # ------------------------------------------------------------ writing
    def write_vxl(self, path, seed=0):
        return write_vxl(self.mat, path, seed)

    def vxl_bytes(self, seed=0):
        return vxl_bytes(self.mat, seed)


# ---------------------------------------------------------------- VXL writer


def _fast_ctz(x):
    return (x & -x).bit_length() - 1


def _encode_general(sol, ex, c4, DEPTH):
    runs = []
    z = 0
    while z < DEPTH:
        if (sol >> z) & 1:
            a = z
            while z < DEPTH and (sol >> z) & 1:
                z += 1
            runs.append((a, z))
        else:
            z += 1
    pieces = []  # (S, top_len, bottom_len, solid_end)
    for a, b in runs:
        last = b == DEPTH
        z = a
        while z < b:
            S = z
            while z < b and (ex >> z) & 1:
                z += 1
            top = z - S
            while z < b and not (ex >> z) & 1:
                z += 1
            if z >= b:
                pieces.append((S, top, 0, b))
                break
            e = z
            while e < b and (ex >> e) & 1:
                e += 1
            if e == b and not last:
                pieces.append((S, top, e - z, b))
                z = b
            else:
                pieces.append((S, top, 0, z))
    out = bytearray()
    for i, (S, top, bot, end) in enumerate(pieces):
        lastp = i == len(pieces) - 1
        if lastp:
            bot = 0
        n = 0 if lastp else 1 + top + bot
        A = pieces[i - 1][3] if i else 0
        out += bytes((n, S, S + top - 1, A))
        out += c4[S:S + top].tobytes()
        if bot:
            out += c4[end - bot:end].tobytes()
    return out


def write_vxl(mat, path, seed=0):
    out = vxl_bytes(mat, seed)
    with open(path, "wb") as f:
        f.write(out)
    return len(out)


def vxl_bytes(mat, seed=0):
    S = mat.shape[0]
    D = mat.shape[2]                  # the file's depth is the array's, whatever the module is set to
    FULL = (1 << D) - 1
    # a column's cells as bits, 64 to a word: a taller map has more words
    words = [(a, min(64, D - a)) for a in range(0, D, 64)]
    wts = [(np.uint64(1) << np.arange(n, dtype=np.uint64)) for a, n in words]
    patch = fbm(*np.meshgrid(np.arange(S, dtype=np.float32) / 37.0, np.arange(S, dtype=np.float32) / 37.0, indexing="ij"), seed + 500, 3)
    out = bytearray()
    CH = 32  # rows (x) per chunk: bounds the temporary arrays
    # the file stores columns with x fastest, y outermost: walk y in chunks
    for y0 in range(0, S, CH):
        y1 = min(S, y0 + CH)
        m = mat[:, y0:y1, :]                       # (S, ch, 64)
        solid = m > 0
        air = ~solid
        ex = np.zeros_like(solid)
        ex[:, :, 0] = True
        ex[:, :, 1:] |= air[:, :, :-1]
        ex[:, :, :-1] |= air[:, :, 1:]
        ex[1:] |= air[:-1]
        ex[:-1] |= air[1:]
        ex[:, 1:] |= air[:, :-1]
        ex[:, :-1] |= air[:, 1:]
        ex &= solid
        ex[:, :, D - 1] = False
        solw = [(solid[:, :, a:a + n].astype(np.uint64) * wt).sum(axis=2, dtype=np.uint64) for (a, n), wt in zip(words, wts)]
        exw = [(ex[:, :, a:a + n].astype(np.uint64) * wt).sum(axis=2, dtype=np.uint64) for (a, n), wt in zip(words, wts)]
        # colours of the exposed cells only
        c4 = np.zeros(m.shape + (4,), np.uint8)
        xi, yi, zi = np.nonzero(ex)
        mi = m[xi, yi, zi]
        base = PAL_ARR[mi]
        j = JIT_ARR[mi][:, None]
        rnd = hash3(xi, yi + y0, zi, seed)[:, None] - 0.5
        tint = 0.93 + 0.14 * patch[xi, yi + y0][:, None]
        col = base * np.where(j > 0, tint, 1.0) + rnd * 2.0 * j
        col = np.clip(col, 0, 255).astype(np.uint8)
        c4[xi, yi, zi, 0] = col[:, 2]
        c4[xi, yi, zi, 1] = col[:, 1]
        c4[xi, yi, zi, 2] = col[:, 0]
        c4[xi, yi, zi, 3] = 0x7F
        for yy in range(y1 - y0):
            sb = [int(v) for v in solw[0][:, yy].tolist()]
            eb = [int(v) for v in exw[0][:, yy].tolist()]
            for k in range(1, len(words)):
                hs, he = solw[k][:, yy].tolist(), exw[k][:, yy].tolist()
                sb = [a | (b << (64 * k)) for a, b in zip(sb, hs)]
                eb = [a | (b << (64 * k)) for a, b in zip(eb, he)]
            cyy = c4[:, yy]
            for x in range(S):
                sol = sb[x]
                ex_ = eb[x]
                a = _fast_ctz(sol)
                if sol == ((FULL >> a) << a):
                    # the common column: air, then solid to the bottom
                    sh = ex_ >> a
                    k = _fast_ctz(~sh)
                    if (sh >> k) == 0:
                        out += bytes((0, a, a + k - 1, 0))
                        out += cyy[x, a:a + k].tobytes()
                        continue
                out += _encode_general(sol, ex_, cyy[x], D)
    return bytes(out)
