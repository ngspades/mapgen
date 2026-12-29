"""Settlements: the city (curved streets, districts, garages, a subway and a
ruined quarter), villages, farms, harbours and the two team bases."""

import numpy as np

from . import landmarks as LM
from . import skyline as SK
from . import structures as ST
from . import voxels as V
from .noise import fbm

AIR = V.AIR
P = 36           # city block pitch
STREET = 8       # street width (an avenue is 11), with a 2 block pavement each side


def _warp(X, Y, seed, amp=0.0):
    # amp 0: a true grid, straight streets and square blocks (the game is made of blocks);
    # a few blocks of warp would bend the streets, and buildings would have to turn with them
    dx = (fbm(X / 85.0 + 1.3, Y / 85.0 + 7.1, seed + 201, 3) - 0.5) * 2 * amp
    dy = (fbm(X / 85.0 + 5.7, Y / 85.0 + 2.2, seed + 202, 3) - 0.5) * 2 * amp
    return dx, dy


def stairs_down(ctx, x, y, phi, z_surface, z_floor, width=2.6):
    """a stair from the surface cell z_surface down to a floor at z_floor, running in direction
    phi from (x, y); headroom 4, open to the sky above the surface."""
    w = ctx.w
    n = z_floor - z_surface
    c, s = round(float(np.cos(phi)), 9), round(float(np.sin(phi)), 9)
    # every column of the trench gets one floor: the shallowest step that covers it,
    # so a column is never cut deeper by one step and floored higher by another
    cols = {}
    for i in range(0, n + 6):
        fz = z_surface + 1 + min(i, n)
        cx, cy = x + c * i, y + s * i
        for off in np.arange(-width / 2, width / 2 + 0.01, 0.5):
            key = (int(round(cx - s * off)), int(round(cy + c * off)))
            cols[key] = min(cols.get(key, 99), fz)
    for (px, py), fz in cols.items():
        for z in range(max(1, z_surface - 4), fz):
            w.put(px, py, z, AIR)
        w.put(px, py, fz, V.TILE)
    # the trench's sides: a concrete retaining wall down to the trench floor (the
    # ground beside a stair never overhangs it), and a rail where it is deep
    for (px, py), fz in cols.items():
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (px + dx, py + dy)
            if q in cols:
                continue
            for z in range(z_surface + 1, fz + 1):
                w.put(q[0], q[1], z, V.CONCRETE)
            if fz - z_surface >= 3 and w.get(q[0], q[1], z_surface) != AIR:
                w.put_if_air(q[0], q[1], z_surface - 1, V.METAL)


def corridor(ctx, p0, p1, z_floor, width=4, height=5):
    """an underground corridor between two points, floor at z_floor"""
    w = ctx.w
    n = int(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) + 1
    for i in range(n + 1):
        t = i / max(1, n)
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        for dx in range(-width // 2, width // 2 + 1):
            for dy in range(-width // 2, width // 2 + 1):
                X, Y = int(round(x)) + dx, int(round(y)) + dy
                if not (0 < X < ctx.S - 1 and 0 < Y < ctx.S - 1):
                    continue
                for z in range(z_floor - height, z_floor):
                    w.mat[X, Y, z] = AIR
                w.mat[X, Y, z_floor] = V.TILE


def _dilate(m, r):
    out = m.copy()
    for _ in range(r):
        o = out.copy()
        o[1:] |= out[:-1]
        o[:-1] |= out[1:]
        o[:, 1:] |= out[:, :-1]
        o[:, :-1] |= out[:, 1:]
        out = o
    return out


def _entry_streets(gen, cx, cy, R, X, Y, x0, y0, grid_street):
    """a mask of the streets that join the roads to the town's grid: each road's
    last stretch up to the town (sampled where it crosses the town's edge) and
    a straight street from there along the main axis to the first grid street"""
    nx, ny = X.shape
    entry = np.zeros((nx, ny), bool)
    for road in getattr(gen, "roads", []):
        pts = road.pts
        hw = road.hw + 0.5
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        ins = d < R - 3
        if not ins.any() or ins.all():
            continue
        for i in np.nonzero(ins[:-1] != ins[1:])[0]:
            j = i if ins[i] else i + 1                    # the first sample inside the town
            # the road's own stretch across the town's edge
            for k in range(max(0, j - 10), min(len(pts), j + 10)):
                if d[k] < R - 4 and k != j:
                    continue
                px, py = pts[k]
                m = np.hypot(X - px, Y - py) <= hw
                entry |= m & (np.hypot(X - cx, Y - cy) < R + 2)
            # then straight in, along the axis that points most at the centre
            ex, ey = pts[j]
            dx, dy = cx - ex, cy - ey
            sx, sy = (np.sign(dx), 0.0) if abs(dx) >= abs(dy) else (0.0, np.sign(dy))
            for k in range(0, int(R) + P):
                px, py = ex + sx * k, ey + sy * k
                ix, iy = int(round(px)) - x0, int(round(py)) - y0
                if not (0 <= ix < nx and 0 <= iy < ny):
                    break
                if k > 3 and grid_street[ix, iy]:
                    break
                band = (np.abs((X - px) * sy - (Y - py) * sx) <= hw) & \
                       (np.abs((X - px) * sx + (Y - py) * sy) <= 0.6)
                entry |= band
    return entry


def build_city(ctx, site, gen):
    S = ctx.S
    rng = ctx.rng
    w = ctx.w
    seed = ctx.seed
    cx, cy = site.x, site.y
    R = site.radius - 2
    th = gen.theme
    styles = list(th.city_styles or CITY_STYLES)
    gz = V.WATER_Z - int(round(site.elev))            # the level the site was flattened to
    x0, x1 = max(2, cx - R - 26), min(S - 2, cx + R + 26)
    y0, y1 = max(2, cy - R - 26), min(S - 2, cy + R + 26)
    X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32), indexing="ij")
    dxw, dyw = _warp(X, Y, seed)
    a = (X + dxw - cx) / P + 0.5
    b = (Y + dyw - cy) / P + 0.5
    ia, ib = np.round(a), np.round(b)
    da = np.abs(a - ia) * P
    db = np.abs(b - ib) * P
    ava = (ia % 3 == 0)
    avb = (ib % 3 == 0)
    wa = np.where(ava, 5.5, 4.0)
    wb = np.where(avb, 5.5, 4.0)
    nrm = fbm(X / 40.0, Y / 40.0, seed + 203, 3)
    dist = np.hypot(X - cx, Y - cy) * (1.0 + 0.16 * nrm)
    # the town's outline is made of whole blocks, not a circle: a block is in when
    # it is near enough for its lobe of the outline (a slow noise over the
    # blocks), so the town reaches out along some streets and stops short on
    # others, and the country comes in between its arms
    blk_a, blk_b = np.floor(a), np.floor(b)
    dblk = np.hypot(blk_a, blk_b) * P
    lobes = fbm(blk_a * 0.37 + 3.1, blk_b * 0.37 + 7.7, seed + 207, 2)
    block_in = ((dblk < R * (0.60 + 0.58 * lobes)) & (dblk <= R + 4)) | (dblk < P * 1.2)
    inside = _dilate(block_in, 7)                       # with the streets round its outer blocks
    # where a road arrives: the road itself up to the town, then a straight street
    # along the grid to the nearest street, so no road ends against a lawn or a wall
    entry = _entry_streets(gen, cx, cy, R, X, Y, x0, y0, ((da < wa) | (db < wb)) & inside)
    street = (((da < wa) | (db < wb)) & inside) | entry
    walk = (((da < wa + 2.2) | (db < wb + 2.2)) & inside) & ~street
    blocked = _dilate(entry, 2)
    avenue = street & ((ava & (da < wa)) | (avb & (db < wb)))
    # the ruined quarter
    ang = rng.uniform(0, 2 * np.pi)
    rc = (cx + np.cos(ang) * R * 0.45, cy + np.sin(ang) * R * 0.45)
    rr = R * 0.34
    dec_field = np.clip(1.25 - np.hypot(X - rc[0], Y - rc[1]) / rr + (fbm(X / 30.0, Y / 30.0, seed + 204, 2) - 0.5) * 0.9, 0, 1)
    gen.ruin_center = rc
    gen.ruin_radius = rr
    # ground: streets, sidewalks and plazas
    mat = w.mat
    # the whole town (and the roads' ends) on one level: cut what stands above,
    # fill what is below, so no street cell hangs in the air or sits in a pit
    ST.level_ground(ctx, x0, x1, y0, y1, inside | entry, gz, V.GRASS)
    zs = gz
    layer = mat[x0:x1, y0:y1, zs]
    block_ground = np.where(dist / R < 0.5, th.walk, th.village_ground or V.GRASS).astype(np.uint8)
    layer[inside] = block_ground[inside]
    layer[street] = th.street
    layer[walk] = th.walk
    # lane lines on avenues
    line = avenue & (((X + Y).astype(int) // 3) % 2 == 0) & (((da < 0.6) & ava) | ((db < 0.6) & avb))
    if th.lane_lines:
        layer[line] = V.ROAD_LINE
    # decayed streets: grass and gravel creep in, cracks
    crack = street & (fbm(X / 6.0, Y / 6.0, seed + 205, 2) < 0.18 + 0.4 * dec_field) & (dec_field > 0.15)
    layer[crack] = np.where(fbm(X / 3.0, Y / 3.0, seed + 206, 2)[crack] > 0.5, V.GRAVEL, V.GRASS_DRY).astype(np.uint8)
    ctx.claim[x0:x1, y0:y1][inside] = 2
    gen.city_entries = int(entry.any())
    ctx.claim[x0:x1, y0:y1][street | walk] = 1
    # the plaza in the middle
    plaza_r = 15
    cheb = np.maximum(np.abs(X - cx), np.abs(Y - cy))
    pm = cheb < plaza_r
    layer[pm] = V.TILE
    ring = (cheb > 4.2) & (cheb < 5.4)
    for k in (1, 2):
        mat[x0:x1, y0:y1, gz - k][ring] = V.CONCRETE
    tall = V.DEPTH > 64 and th.sky_floors > 0
    hq = SK.hq(ctx, cx, cy, gz, th) if tall else None
    if hq:
        gen.skyline["hq"] = (cx, cy, hq[0] * ST.STOREY // 2, hq[0])
    else:
        for k in range(1, 12):
            for dx in (0, 1):
                for dy in (0, 1):
                    w.put(cx + dx, cy + dy, gz - k, V.TILE if k < 10 else V.GLASS)
    # the subway under the avenues
    sub_mask = avenue & ((ava & (da < 2.3)) | (avb & (db < 2.3))) & (dist < R * 0.82)
    zc, zf = gz + 3, gz + 8
    sub_pts = None
    if th.subway and zf < V.WATER_Z - 2:
        for z in range(zc, zf):
            mat[x0:x1, y0:y1, z][sub_mask] = AIR
        mat[x0:x1, y0:y1, zf][sub_mask] = V.TILE
        mat[x0:x1, y0:y1, zc - 1][sub_mask] = V.CONCRETE
        ii = np.argwhere(sub_mask)
        sub_pts = ii[::3] + np.array([x0, y0])
        # entrances: a stair at a few spots along avenues, running along the avenue
        picks = ii[rng.permutation(len(ii))[:min(len(ii), 400)]] + np.array([x0, y0])
        placed = []
        for p in picks:
            if any(np.hypot(p[0] - q[0], p[1] - q[1]) < 38 for q in placed):
                continue
            if len(placed) >= 6:
                break
            ix, iy = p[0] - x0, p[1] - y0
            # run along the avenue: the direction of the line the point is on
            along_b = ava[ix, iy] and da[ix, iy] < wa[ix, iy]    # on a constant-a line: runs along y
            phi = np.pi / 2 if along_b else 0.0
            if not (da[ix, iy] < 0.8 or db[ix, iy] < 0.8):
                continue
            # the stair itself must stay within the street (the avenue is 7 wide, the tunnel 5)
            stairs_down(ctx, p[0], p[1], phi, gz, zf, 2.4)
            placed.append(p)
    # blocks
    cells = []
    kmax = int(R / P) + 2
    for ka in range(-kmax, kmax + 1):
        for kb in range(-kmax, kmax + 1):
            Xw, Yw = cx + ka * P, cy + kb * P
            dx0, dy0 = _warp(np.array([Xw], np.float32), np.array([Yw], np.float32), seed)
            bx, by = float(Xw - dx0[0]), float(Yw - dy0[0])
            d = np.hypot(bx - cx, by - cy)
            ix_, iy_ = int(round(bx)) - x0, int(round(by)) - y0
            if not (0 <= ix_ < X.shape[0] and 0 <= iy_ < X.shape[1]) or not block_in[ix_, iy_]:
                continue
            theta = 0.0                                   # every building is axis aligned
            cells.append((ka, kb, bx, by, theta, d))
    n_garage = 0
    n_ruined = 0
    n_towers = 0
    gar = []
    # the garages are chosen, not left to chance: one block in six of the middle
    # ring (at least three), so every town has car parks under it
    ring = [i for i, cell in enumerate(cells) if 0.35 < cell[5] / R < 0.9]
    n_want = min(len(ring), max(3, len(cells) // 6))
    garage_blocks = set(int(i) for i in rng.choice(ring, size=n_want, replace=False)) if ring else set()
    if not th.garages:
        garage_blocks = set()
    # the theme's landmark takes the block nearest the plaza
    near = sorted((cell[5], i) for i, cell in enumerate(cells) if cell[5] / R >= 0.13)
    lm_block = near[0][1] if (th.city_landmark and near) else -1
    garage_blocks.discard(lm_block)
    for bi, (ka, kb, bx, by, theta, d) in enumerate(cells):
        dn = d / R
        if dn < 0.13:
            continue                                           # the plaza
        ix, iy = int(np.clip(bx - x0, 0, X.shape[0] - 1)), int(np.clip(by - y0, 0, X.shape[1] - 1))
        decay_local = float(dec_field[ix, iy])
        B = 22
        r = rng.random()
        st = styles[int(rng.integers(len(styles)))]

        def at(du, dv):
            return bx + du, by + dv

        def clear(px, py, wx, wy):
            """no part of a lot (and its apron) on an entry street"""
            ax0, ax1 = int(px - wx / 2 - 2) - x0, int(px + wx / 2 + 3) - x0
            ay0, ay1 = int(py - wy / 2 - 2) - y0, int(py + wy / 2 + 3) - y0
            return not blocked[max(0, ax0):max(0, ax1), max(0, ay0):max(0, ay1)].any()

        def deco(base=0.0):
            dd = max(base, decay_local * 1.1) if decay_local > 0.25 else base
            if rng.random() < 0.07:
                dd = max(dd, rng.uniform(0.3, 0.8))
            return float(np.clip(dd, 0, 1))
        if not clear(bx, by, B, B):
            # an entry street runs through this block: a few trees, nothing built
            _park(ctx, bx, by, theta, B, gz, rng, decay_local, only_trees=blocked, origin=(x0, y0))
            continue
        if bi == lm_block:
            getattr(LM, th.city_landmark)(ctx, bx, by, gz)
            continue
        if bi in garage_blocks and gz + 9 < V.WATER_Z - 1:
            # a garage with its underground car park, its bays to the nearer street side
            dd = deco()
            box = ST.garage(ctx, bx, by, 19, 17, np.pi if (by - cy) > 0 else 0.0, gz, "concrete", decay=dd)
            if box:
                n_garage += 1
                gar.append((bx, by))
                continue
        if r < 0.07:
            # park
            _park(ctx, bx, by, theta, B, gz, rng, decay_local)
            continue
        if dn > 0.62 and r < (0.40 if dn < 0.78 else 0.72):
            # houses with yards: four to a block, or two bigger ones; the door to the street
            if rng.random() < 0.5:
                lots = [(-5.5, -5.5, 10, 9), (5.5, -5.5, 10, 9), (-5.5, 5.5, 10, 9), (5.5, 5.5, 10, 9)]
            else:
                lots = [(0.0, -5.5, 15, 10), (0.0, 5.5, 15, 10)]
            for qu, qv, hx, hy in lots:
                px, py = at(qu, qv)
                dd = deco()
                if not clear(px, py, hx, hy):
                    continue
                ST.building(ctx, px, py, hx, hy, theta, gz, int(rng.integers(1, 3)), styles[int(rng.integers(len(styles)))],
                            decay=dd, roof=th.house_roof, door_v=-1 if qv < 0 else 1, partition=hx >= 13,
                            apron_mat=th.village_ground or V.GRASS)
                if dd > 0.3:
                    n_ruined += 1
            continue
        if th.warehouses and dn > 0.55 and r < 0.70:
            # a warehouse
            dd = deco()
            ST.building(ctx, bx, by, 20, 17, theta, gz, 2, "metal" if rng.random() < 0.5 else "concrete",
                        decay=dd, windows=False, hall=True, door_v=1, partition=False)
            continue
        if r < (0.20 + 0.55 * dn if tall else 0.80):
            # two mid-rise blocks side by side
            for qv in (-5.5, 5.5):
                px, py = at(0, qv)
                dd = deco()
                if not clear(px, py, 20, 10):
                    continue
                ST.building(ctx, px, py, 20, 10, theta, gz, min(th.max_floors, int(rng.integers(2, 4))),
                            styles[int(rng.integers(len(styles)))], roof=th.block_roof,
                            decay=dd, shop=rng.random() < 0.4, door_v=-1 if qv < 0 else 1)
            continue
        # one big building; taller towards the centre
        floors = min(th.max_floors, int(np.clip(round(6.5 - dn * 7 + rng.integers(-1, 2)), 2, 6)))
        dd = deco()
        bw, bd = 19 + int(rng.integers(0, 3)), 17 + int(rng.integers(0, 3))
        if not clear(bx, by, bw, bd):
            _park(ctx, bx, by, theta, B, gz, rng, decay_local)
            continue
        if tall:
            # a skyscraper: taller towards the middle, with a helipad when it is high enough
            top = th.sky_floors
            floors = int(np.clip(round(top - dn * (top - 6) * 1.1 + rng.integers(-2, 3)), 6, top))
            floors = min(floors, SK.room_floors(gz))
            tstyle = ["glass", "steel", "stone"][int(rng.integers(3))]
            if SK.tower(ctx, bx, by, gz, floors, tstyle, wx=bw + 1, wy=bd + 3, door_v=int(rng.choice([-1, 1])),
                        decay=dd, pad=6.0 if floors >= 13 else 0.0):
                n_towers += 1
                if dd > 0.3:
                    n_ruined += 1
                continue
        ST.building(ctx, bx, by, bw, bd, theta, gz, floors, st, roof=th.tower_roof,
                    decay=dd, shop=(dn < 0.45 and rng.random() < 0.5), door_v=int(rng.choice([-1, 1])))
        if dd > 0.3:
            n_ruined += 1
    # connect each garage's car park to the subway
    if sub_pts is not None and len(sub_pts) and gar:
        for gx, gy in gar:
            dd = np.hypot(sub_pts[:, 0] - gx, sub_pts[:, 1] - gy)
            j = int(np.argmin(dd))
            corridor(ctx, (gx, gy), tuple(sub_pts[j]), zf, width=4, height=5)
    # street lamps and trees on the sidewalks
    lamp = walk & (((X.astype(int) * 3 + Y.astype(int) * 5) % 31) == 0)
    for ix, iy in np.argwhere(lamp):
        px, py = x0 + ix, y0 + iy
        if dec_field[ix, iy] > 0.6 and rng.random() < 0.6:
            continue
        for k in range(1, 5):
            w.put_if_air(px, py, gz - k, V.METAL)
        w.put_if_air(px, py, gz - 5, V.LAMP)
    gen.city_info = dict(garages=n_garage, ruined=n_ruined, blocks=len(cells), gz=gz, towers=n_towers)
    return gen.city_info


def _park(ctx, bx, by, theta, B, gz, rng, decay, only_trees=None, origin=(0, 0)):
    """a square of grass with gravel paths, a bench and small trees set well in
    from its edges (a crown never reaches the pavement). With `only_trees` (the
    entry streets that cut this block) it is a green with trees clear of them."""
    w = ctx.w
    kind = "street" if decay < 0.5 else "dead"
    inner = B / 2 - 5                       # the small trees' crowns reach about 4 blocks
    if only_trees is not None:
        for _ in range(8):
            px = int(bx + rng.uniform(-inner, inner))
            py = int(by + rng.uniform(-inner, inner))
            ix, iy = px - origin[0], py - origin[1]
            win = only_trees[max(0, ix - 5):ix + 6, max(0, iy - 5):iy + 6]
            if 5 <= ix < only_trees.shape[0] - 5 and 5 <= iy < only_trees.shape[1] - 5 and not win.any():
                ST.tree(ctx, px, py, gz, kind, rng)
        return
    x0, x1, y0, y1, u, v = ST.frame(bx, by, B, B, theta, 1)
    inside = (np.abs(u) < B / 2) & (np.abs(v) < B / 2)
    ST.level_ground(ctx, x0, x1, y0, y1, inside, gz, V.GRASS if decay < 0.4 else V.GRASS_DRY)
    path = inside & ((np.abs(u) < 1.2) | (np.abs(v) < 1.2))
    cx0, cx1, cy0, cy1 = ST.clip_bbox(ctx.S, x0, x1, y0, y1)
    p = path[cx0 - x0:cx1 - x0, cy0 - y0:cy1 - y0]
    w.mat[cx0:cx1, cy0:cy1, gz][p] = V.GRAVEL
    # a tree in each quarter of the square, away from the paths and the edges
    for qx in (-1, 1):
        for qy in (-1, 1):
            px = int(bx + qx * rng.uniform(3.5, inner))
            py = int(by + qy * rng.uniform(3.5, inner))
            ST.tree(ctx, px, py, gz, kind, rng)
    # benches by the paths
    for dx in (-1, 0, 1):
        w.put_if_air(int(bx) + dx + 3, int(by) + 2, gz - 1, V.WOOD)
        w.put_if_air(int(bx) + dx - 3, int(by) - 2, gz - 1, V.WOOD)
    ctx.claim[max(0, x0):min(ctx.S, x1), max(0, y0):min(ctx.S, y1)] = np.maximum(ctx.claim[max(0, x0):min(ctx.S, x1), max(0, y0):min(ctx.S, y1)], 2)


CITY_STYLES = ST.CITY_STYLES


# ---------------------------------------------------------------- villages


def _ring_house(ctx, site, gz, ang, rad, rng, floors=1, big=False, style=None, decay=0.0, th=None):
    """a house on the ring round the square, facing its middle; only quarter turns,
    so its walls stay on the block grid"""
    px = site.x + np.cos(ang) * rad
    py = site.y + np.sin(ang) * rad
    wx, wy = (14, 10) if big else (10, 8)
    if abs(np.sin(ang)) >= abs(np.cos(ang)):
        theta, door_v = 0.0, (-1 if np.sin(ang) > 0 else 1)
    else:
        theta, door_v = np.pi / 2, (1 if np.cos(ang) > 0 else -1)
    vs = th.village_styles
    ST.building(ctx, px, py, wx, wy, theta, gz, floors, style or vs[int(rng.integers(len(vs)))],
                decay=decay, roof=th.village_roof, door_v=door_v, partition=big,
                apron_mat=th.village_ground or (V.GRASS_DRY if decay else V.GRASS))


def _fence(ctx, pts, gz, mat=V.WOOD_DARK):
    w = ctx.w
    for x, y in pts:
        zt = ST.ground_z(ctx, x, y, 0)
        w.put_if_air(x, y, zt - 1, mat)
        if (x + y) % 3 == 0:
            w.put_if_air(x, y, zt - 2, mat)


def _claim_disk(ctx, cx, cy, r, val):
    x0, x1 = max(0, int(cx - r)), min(ctx.S, int(cx + r + 1))
    y0, y1 = max(0, int(cy - r)), min(ctx.S, int(cy + r + 1))
    X = np.arange(x0, x1)[:, None]
    Y = np.arange(y0, y1)[None, :]
    m = np.hypot(X - cx, Y - cy) <= r
    sub = ctx.claim[x0:x1, y0:y1]
    sub[m] = np.maximum(sub[m], val)


def build_village(ctx, site, gen):
    rng = ctx.rng
    w = ctx.w
    gz = ST.ground_z(ctx, site.x, site.y, 5)
    _claim_disk(ctx, site.x, site.y, 36, 2)
    n = int(rng.integers(8, 13))
    start = rng.uniform(0, 6.28)
    abandoned = rng.random() < 0.3
    for i in range(n):
        ang = start + i * (2 * np.pi / n) + rng.uniform(-0.12, 0.12)
        rad = rng.uniform(19.0, 23.0) if i % 2 else rng.uniform(26.0, 30.0)
        dd = rng.uniform(0.5, 0.95) if abandoned or rng.random() < 0.15 else 0.0
        _ring_house(ctx, site, gz, ang, rad, rng, floors=int(rng.integers(1, 3)), decay=dd, th=gen.theme)
    # the biggest building: a hall on the square
    hall = gen.theme.village_hall
    if hall == "church":
        LM.church(ctx, site.x + 7, site.y - 5, gz, small=True)
    elif hall == "mosque":
        LM.mosque(ctx, site.x + 7, site.y - 5, gz, small=True)
        for dx, dy in ((-12, 5), (-5, 12), (-12, 12), (-4, 4)):
            ST.tree(ctx, site.x + dx, site.y + dy, ST.ground_z(ctx, site.x + dx, site.y + dy, 0), "palm", rng)
    elif hall == "shrine":
        LM.shrine(ctx, site.x + 7, site.y - 6, gz)
    else:
        ST.building(ctx, site.x + 8, site.y - 6, 15, 11, 0.0, gz, 2, "brick", pitched=True,
                    door_v=1, decay=0.7 if abandoned else 0.0, partition=True)
    # a well
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if max(abs(dx), abs(dy)) == 2 or (abs(dx) + abs(dy) == 4):
                w.put(site.x - 8 + dx, site.y + 8 + dy, gz - 1, V.RUBBLE)
    gen.village_info = getattr(gen, "village_info", [])
    return abandoned


def build_farm(ctx, site, gen):
    w = ctx.w
    gz = ST.ground_z(ctx, site.x, site.y, 5)
    _claim_disk(ctx, site.x, site.y, 30, 2)
    th = 0.0
    ST.building(ctx, site.x, site.y, 14, 10, th, gz, 2, gen.theme.village_styles[0], roof=gen.theme.village_roof,
                door_v=1, partition=True, apron_mat=V.GRASS_DRY)
    ST.building(ctx, site.x + 20, site.y + 3, 16, 12, th, gz, 2, "wood", pitched=True, door_v=-1, hall=True, windows=False,
                apron_mat=V.GRASS_DRY)
    ST.tower(ctx, site.x - 14, site.y + 2, 3.2, gz, 14, V.CONCRETE, V.METAL)
    th_ = gen.theme
    if th_.name in ("farm", "europe"):
        LM.windmill(ctx, site.x - 2, site.y - 18, ST.ground_z(ctx, site.x - 2, site.y - 18, 2))
    for i in range(7):                                        # hay in the yard
        LM.hay(ctx, site.x + 6 + (i % 4) * 3, site.y + 12 + (i // 4) * 3)
    # crop fields around, stripes that follow the farm's angle
    X, Y = np.meshgrid(np.arange(site.x - 60, site.x + 61), np.arange(site.y - 60, site.y + 61), indexing="ij")
    c, s = np.cos(th), np.sin(th)
    u = (X - site.x) * c + (Y - site.y) * s
    v = -(X - site.x) * s + (Y - site.y) * c
    for k, (cu, cv) in enumerate(((-18, -28), (22, -28), (-18, 30), (28, 28))):
        fm = (np.abs(u - cu) < 13) & (np.abs(v - cv) < 11)
        stripe = (np.floor(u / 2.0).astype(int) % 2) == 0
        fx0, fy0 = site.x - 60, site.y - 60
        for ix, iy in np.argwhere(fm):
            xx, yy = fx0 + ix, fy0 + iy
            if not (2 <= xx < ctx.S - 2 and 2 <= yy < ctx.S - 2):
                continue
            zt = int(np.argmax(w.mat[xx, yy] > 0))
            if zt >= V.WATER_Z:
                continue
            w.mat[xx, yy, zt] = V.FARM if stripe[ix, iy] else V.FARM2
            ctx.claim[xx, yy] = max(ctx.claim[xx, yy], 2)


def build_harbor(ctx, site, gen, elev):
    w = ctx.w
    gz = ST.ground_z(ctx, site.x, site.y, 5)
    # the nearest water direction
    best = None
    for r in range(6, 70, 2):
        for a in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            x = int(site.x + np.cos(a) * r)
            y = int(site.y + np.sin(a) * r)
            if 0 < x < ctx.S - 1 and 0 < y < ctx.S - 1 and elev[x, y] <= 0:
                best = a
                break
        if best is not None:
            break
    for i in range(2):
        ST.building(ctx, site.x + (-16 if i == 0 else 16), site.y, 14, 10, 0.0, gz, 2, "metal",
                    hall=True, windows=False, partition=False, door_v=1)
    ST.building(ctx, site.x, site.y - 15, 12, 9, 0.0, gz, 2, "plaster", pitched=True, door_v=1)
    if best is None:
        return
    # a pier: deck two cells over the water on posts, out 38 cells with a kink
    for i in range(0, 40):
        bend = 0.12 * np.sin(i / 9.0)
        cc, ss = np.cos(best + bend), np.sin(best + bend)
        x = site.x + cc * (8 + i)
        y = site.y + ss * (8 + i)
        for off in range(-2, 3):
            px = int(round(x - ss * off))
            py = int(round(y + cc * off))
            if not (2 < px < ctx.S - 2 and 2 < py < ctx.S - 2):
                continue
            zt = int(np.argmax(w.mat[px, py] > 0))
            deck = V.WATER_Z - 2 if zt >= V.WATER_Z - 1 else max(1, zt - 1)
            w.mat[px, py, deck] = V.WOOD
            if abs(off) == 2 and (i % 4 == 0):
                for z in range(deck + 1, V.WATER_Z):
                    if w.mat[px, py, z] == AIR:
                        w.mat[px, py, z] = V.WOOD_DARK
            if abs(off) == 2:
                w.put_if_air(px, py, deck - 1, V.WOOD_DARK)


def build_base(ctx, site, gen, away_from, elev):
    """a walled compound: an irregular wall with gates, towers, barracks, a command
    hall over an underground bunker, and a tunnel out of the bunker"""
    rng = ctx.rng
    w = ctx.w
    S = ctx.S
    seed = ctx.seed
    gz = ST.ground_z(ctx, site.x, site.y, 5)
    H = 28                                   # half side of the wall's square: the barracks end at 21
    _claim_disk(ctx, site.x, site.y, H * 1.45, 3)
    # the wall: straight, 2 thick, 5 high, a gate in the middle of each side and a
    # stretch or two fallen down; a watchtower at every corner
    wob_seed = seed + 310 + site.x
    for i in range(-H, H + 2):
        for side in range(4):
            for th in (0, 1):
                if side == 0:
                    x, y = site.x + i, site.y - H - th
                elif side == 1:
                    x, y = site.x + i, site.y + H + th
                elif side == 2:
                    x, y = site.x - H - th, site.y + i
                else:
                    x, y = site.x + H + th, site.y + i
                if not (1 < x < S - 2 and 1 < y < S - 2):
                    continue
                height = 5
                if abs(i) <= 3 or abs(i - 1) <= 3:           # the gate
                    height = 0
                fall = fbm(np.array([x / 9.0]), np.array([y / 9.0]), wob_seed, 2)[0]
                if fall > 0.72:
                    height = max(0, height - 3)             # a collapsed stretch
                zt = int(np.argmax(w.mat[x, y] > 0))
                for k in range(1, height + 1):
                    w.put(x, y, zt - k, V.CONCRETE if k < height or fall < 0.62 else V.RUBBLE)
    for cx_, cy_ in ((-H, -H), (H, -H), (-H, H), (H, H)):
        x, y = site.x + cx_, site.y + cy_
        ST.watchtower(ctx, x, y, ST.ground_z(ctx, x, y, 1), 10)
    # inside
    ST.building(ctx, site.x, site.y, 17, 13, 0.0, gz, 2, "concrete", door_v=1, partition=True)
    for i, (dx, dy) in enumerate(((-15, -13), (15, -13), (-15, 13), (15, 13))):
        ST.building(ctx, site.x + dx, site.y + dy, 12, 9, 0.0, gz, 1, "wood", pitched=True,
                    door_v=1 if dy < 0 else -1, partition=False, apron_mat=V.GRAVEL)
    # the bunker below the hall, and the way out
    zf = gz + 8
    if zf < V.WATER_Z - 2:
        for z in range(gz + 3, zf):
            for x in range(site.x - 8, site.x + 9):
                for y in range(site.y - 6, site.y + 7):
                    if (x - site.x) % 6 == 0 and (y - site.y) % 6 == 0:
                        continue
                    w.put(x, y, z, AIR)
        for x in range(site.x - 8, site.x + 9):
            for y in range(site.y - 6, site.y + 7):
                w.put(x, y, zf, V.TILE)
        # stairs from inside the hall's ground floor into the bunker
        stairs_down(ctx, site.x - 5, site.y + 3, 0.0, gz, zf, 2.2)
        # the tunnel: away from the other base, winding, ending where it meets daylight
        dx, dy = site.x - away_from[0], site.y - away_from[1]
        a0 = np.arctan2(dy, dx) + rng.uniform(-0.5, 0.5)
        x, y = float(site.x), float(site.y)
        a = a0
        end = None
        for i in range(0, 95):
            a += (fbm(np.array([i * 0.07]), np.array([site.x * 0.1]), seed + 330, 2)[0] - 0.5) * 0.18
            x += np.cos(a)
            y += np.sin(a)
            X, Y = int(round(x)), int(round(y))
            if not (6 < X < S - 6 and 6 < Y < S - 6):
                break
            if i < 10:
                continue
            ground = int(np.argmax(w.mat[X, Y] > 0))
            for ddx in range(-1, 2):
                for ddy in range(-1, 2):
                    for z in range(zf - 4, zf):
                        w.put(X + ddx, Y + ddy, z, AIR)
                    w.put(X + ddx, Y + ddy, zf, V.TILE)
            if ground > zf - 4:
                end = (X, Y)
                break
        if end is None:
            # still under rock: climb out with a stair
            n_up = max(4, zf - ST.ground_z(ctx, int(x), int(y), 0))
            sx = int(min(max(x + np.cos(a) * n_up, 8), S - 8))
            sy = int(min(max(y + np.sin(a) * n_up, 8), S - 8))
            stairs_down(ctx, sx, sy, a + np.pi, ST.ground_z(ctx, sx, sy, 0), zf, 2.2)
    return gz
