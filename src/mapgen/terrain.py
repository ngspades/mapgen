"""Heightfield, erosion, rivers and biomes.

Heights are "elevation" in blocks above the water: 0 or less is water (the
game draws its water plane at z = 63, so a column whose top is z = 63 is
water), 1 is a beach, 15 a hill, 50 a peak. The voxel stage turns elevation e
into the surface z = 63 - e.
"""

import heapq

import numpy as np

from .noise import blur, fbm, grid, slope_of, smoothstep, value_noise

DEPTH = 64
MAX_ELEV = 56

# biome ids, also the order of the membership scores
SNOW, ROCK, BEACH, DESERT, SAVANNA, PLAINS, FOREST, SWAMP, TAIGA = range(9)
BIOME_NAMES = ["snow", "rock", "beach", "desert", "savanna", "plains", "forest", "swamp", "taiga"]


def thermal_erosion(h, iters=24, talus=2.4, rate=0.45, fixed=None):
    """slide material off every slope steeper than `talus` blocks a block:
    this is what removes the straight cliffs the noise leaves. Cells in the
    boolean array `fixed` (levelled ground) keep their height."""
    h = h.copy()
    keep = None if fixed is None else h[fixed].copy()
    for _ in range(iters):
        delta = np.zeros_like(h)
        for dx, dy, w in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                          (1, 1, 0.7071), (-1, -1, 0.7071), (1, -1, 0.7071), (-1, 1, 0.7071)):
            nb = np.roll(np.roll(h, dx, 0), dy, 1)
            diff = (h - nb) * w
            move = np.clip(diff - talus, 0, None) * 0.5 * rate
            delta -= move
            delta += np.roll(np.roll(move, -dx, 0), -dy, 1)
        h += delta / 4.0
        if keep is not None:
            h[fixed] = keep
    return h


def make_height(size, seed, water_frac=0.2, th=None):
    water_frac = getattr(th, "water_frac", water_frac)
    mount_q = getattr(th, "mount_q", 0.78)
    mount_h = getattr(th, "mount_h", 1.0)
    hills_amp = getattr(th, "hills", 16.0)
    base_amp = getattr(th, "base_amp", 36.0)
    rim_k = getattr(th, "rim", 1.0)
    dunes = getattr(th, "dunes", 0.0)
    X, Y = grid(size)
    u = X / 512.0
    v = Y / 512.0
    # domain warp: nothing in the world follows a grid axis
    wu = u + (fbm(u * 1.4, v * 1.4, seed + 1, 3) - 0.5) * 0.30
    wv = v + (fbm(u * 1.4 + 9, v * 1.4 + 4, seed + 2, 3) - 0.5) * 0.30
    cont = fbm(wu * 3.0 + 3.1, wv * 3.0 + 1.7, seed + 3, 4)
    base = (cont - 0.5) * base_amp
    # mountain zones: the noise is cut at its own 78th percentile, so every seed
    # has mountains over about a fifth of the map, wherever the noise put them
    mfield = fbm(wu * 2.2 + 11.0, wv * 2.2 + 5.0, seed + 4, 3)
    q = float(np.quantile(mfield, mount_q))
    mmask = smoothstep(q - 0.04, q + 0.10, mfield)
    ridge = 1.0 - np.abs(2.0 * fbm(wu * 3.4, wv * 3.4, seed + 5, 5) - 1.0)
    ridge = ridge ** 1.4
    hills = (fbm(wu * 7.0, wv * 7.0, seed + 6, 4) - 0.5) * hills_amp
    crag = (fbm(wu * 16.0, wv * 16.0, seed + 9, 3) - 0.5) * 2.0         # breaks up the summits
    elev = base + mmask * mount_h * (ridge * 58.0 + 10.0 + crag * (6.0 + 10.0 * ridge)) + hills
    # put the sea where the quantile says: ~water_frac of the map is water
    elev -= np.quantile(elev, water_frac) - 0.5
    # a rim of mountains along the map edge (a natural wall, never a straight one)
    edge = np.minimum(np.minimum(X, size - 1 - X), np.minimum(Y, size - 1 - Y))
    rimw = 70.0 + 45.0 * (fbm(u * 3, v * 3, seed + 7, 3) - 0.5)
    rim = np.clip(1.0 - edge / rimw, 0, 1)
    rim = rim * rim * (3 - 2 * rim)
    gate = smoothstep(0.20, 0.50, fbm(u * 4 + 5, v * 4 + 2, seed + 8, 3))   # the wall has gaps
    elev += rim_k * (rim * gate * (12.0 + 26.0 * ridge) + rim * (1 - gate) * 5.0)
    if dunes:
        # dune fields: long ripples across the wind, on the low ground only
        ph = (u * 0.8 + v * 0.6) * 46.0 + 7.0 * fbm(u * 3.0, v * 3.0, seed + 12, 3)
        low = smoothstep(0.5, 3.0, elev) * (1.0 - smoothstep(12.0, 20.0, elev))
        elev += dunes * (0.5 + 0.5 * np.sin(ph)) * low
    # peaks are compressed instead of clipped: a clip leaves flat-topped plateaus
    hi = elev > 34.0
    elev = np.where(hi, 34.0 + 22.0 * np.tanh((elev - 34.0) / 30.0), elev)
    elev = np.clip(elev, -4.0, MAX_ELEV)
    elev = thermal_erosion(elev, iters=22, talus=2.2)
    return elev, ridge


def make_height_rio(size, seed, th=None):
    """Rio de Janeiro: the sea to the south with two crescent bays and their
    beaches, a coastal plain for the city, the forested massif behind it with
    Corcovado standing out toward the sea, and the Sugarloaf on a spit at the
    bay's mouth. Returns (elev, ridge, marks): the marks say where the
    landmarks go."""
    S = size
    s = S / 512.0
    X, Y = grid(S)
    u, v = X / 512.0, Y / 512.0
    zero = np.zeros_like(u)
    coast = S * 0.79 + (fbm(u * 1.7 + 2.0, zero + 0.5, seed + 11, 3) - 0.5) * 60.0 * s
    bay1, bay2 = S * 0.34, S * 0.72
    coast -= 44.0 * s * np.exp(-((X - bay1) / (72.0 * s)) ** 2)        # the long beach
    coast -= 30.0 * s * np.exp(-((X - bay2) / (40.0 * s)) ** 2)        # the small bay
    d = coast - Y                                                       # blocks inland
    n1 = fbm(u * 2.4 + 3.0, v * 2.4 + 1.0, seed + 3, 4)
    plain = 6.0 + 3.5 * n1
    shore = np.where(d > 0, d * 0.17, d * 0.3)
    elev = np.minimum(shore, plain)
    ridge = 1.0 - np.abs(2.0 * fbm(u * 3.2, v * 3.2, seed + 5, 5) - 1.0)
    ridge = ridge ** 1.4
    mm = smoothstep(125.0 * s, 240.0 * s, d + (n1 - 0.5) * 70.0)
    elev = elev + mm * (ridge * 20.0 + 9.0) + (fbm(u * 7.0, v * 7.0, seed + 6, 4) - 0.5) * 7.0 * smoothstep(20.0, 60.0, d)
    # a lagoon behind the long beach
    lx, ly = bay1 - 30.0 * s, S * 0.79 - 150.0 * s
    elev -= 12.0 * np.exp(-(((X - lx) / (44.0 * s)) ** 2 + ((Y - ly) / (26.0 * s)) ** 2))
    # Corcovado: a peak forward of the massif, its sea face the steep one
    px, py = int(S * 0.64), int(S * 0.79 - 150.0 * s)
    dy = Y - py
    r = np.hypot(X - px, np.where(dy > 0, dy * 1.45, dy)) * (1.0 + 0.18 * (fbm(u * 9, v * 9, seed + 13, 2) - 0.5))
    peak = np.clip(1.0 - (r / 64.0) ** 1.2, 0, 1)
    elev = np.maximum(elev, 45.0 * peak + 5.0 * (peak > 0))
    # the Sugarloaf's spit at the eastern bay's mouth
    sx = int(S * 0.86)
    sy = int(min(S - 40, S * 0.79 + 26.0 * s))
    spit = np.hypot(X - (sx - 14), (Y - (sy - 12)) * 1.2)
    elev = np.maximum(elev, np.clip(4.5 - spit / 9.0, -9, 4.5))
    elev = np.clip(elev, -4.0, MAX_ELEV)
    elev = thermal_erosion(elev, iters=22, talus=2.2)
    marks = dict(corcovado=(px, py), sugarloaf=(sx, sy), urca=(sx - 32, sy - 20),
                 city_hint=(int(bay1 - 22 * s), int(S * 0.79 - 44.0 * s - 72)), coast=coast,
                 domes=[(sx, sy, 19.0, 42.0), (sx - 32, sy - 20, 13.0, 18.0)])
    return elev, ridge, marks


def dome_field(size, cx, cy, radius, height, seed):
    """a bare rock dome (applied after the erosion, so its walls stay steep)"""
    X, Y = grid(size)
    r = np.hypot(X - cx, Y - cy) * (1.0 + 0.16 * (fbm(X / 11.0, Y / 11.0, seed + 15, 2) - 0.5))
    return height * np.clip(1.0 - (r / radius) ** 2, 0, 1) ** 0.75


def terrace(elev, seed):
    """rice terraces: wet hillsides cut into level steps three blocks apart.
    Returns (elev, the flat paddies, their risers)."""
    S = elev.shape[0]
    X, Y = grid(S)
    sl = slope_of(blur(elev, 2, 1))
    m = (fbm(X / 80.0, Y / 80.0, seed + 21, 3) > 0.56) & (elev > 4.0) & (elev < 30.0) & (sl > 0.18) & (sl < 1.3)
    m = blur(m.astype(np.float32), 3, 1) > 0.5
    stepped = np.floor(elev / 3.0) * 3.0 + 1.0
    out = np.where(m, stepped, elev)
    flat = m & (slope_of(out) < 0.4)
    return out, flat, m & ~flat


def find_sea(elev):
    return elev <= 0.0


# ---------------------------------------------------------------- paths


def coarse(arr, c):
    n = arr.shape[0] // c
    return arr[: n * c, : n * c].reshape(n, c, n, c).mean(axis=(1, 3))


def dijkstra(cost, starts, goal_mask=None, goal=None, diag=True):
    """cheapest path on a cost grid (cell step cost = mean of both cells * length).
    `goal` is one (i, j), `goal_mask` any cell of a boolean array. Returns the
    list of (i, j) from a start to the goal, or None."""
    n, m = cost.shape
    INF = 1e18
    dist = np.full((n, m), INF)
    prev = {}
    pq = []
    for st in starts:
        dist[st] = 0.0
        heapq.heappush(pq, (0.0, st))
    nbrs = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)]
    if diag:
        nbrs += [(1, 1, 1.4142), (-1, -1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142)]
    end = None
    while pq:
        d, cur = heapq.heappop(pq)
        if d > dist[cur]:
            continue
        if (goal is not None and cur == goal) or (goal_mask is not None and goal_mask[cur]):
            end = cur
            break
        ci, cj = cur
        cc = cost[ci, cj]
        for di, dj, w in nbrs:
            ni, nj = ci + di, cj + dj
            if 0 <= ni < n and 0 <= nj < m:
                nd = d + w * 0.5 * (cc + cost[ni, nj])
                if nd < dist[ni, nj]:
                    dist[ni, nj] = nd
                    prev[(ni, nj)] = cur
                    heapq.heappush(pq, (nd, (ni, nj)))
    if end is None:
        return None
    path = [end]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    return path[::-1]


def chaikin(pts, rounds=3):
    pts = np.asarray(pts, np.float64)
    for _ in range(rounds):
        if len(pts) < 3:
            break
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2] = q
        mid[1::2] = r
        pts = np.vstack([pts[:1], mid, pts[-1:]])
    return pts


def resample(pts, step=1.0):
    pts = np.asarray(pts, np.float64)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(s[-1] / step) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def wiggle(pts, seed, amp=3.0, wavelength=60.0):
    """push a polyline sideways with a slow noise so a path is never a ruler line"""
    pts = np.asarray(pts, np.float64)
    seg = np.diff(pts, axis=0)
    seg = np.vstack([seg, seg[-1:]])
    nrm = np.stack([-seg[:, 1], seg[:, 0]], axis=1)
    nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1])[:, None], 1e-6)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    off = (value_noise(s / wavelength, np.zeros_like(s), seed) - 0.5) * 2.0 * amp
    taper = np.minimum(1.0, np.minimum(s, s[-1] - s) / 12.0)
    return pts + nrm * (off * taper)[:, None]


# ---------------------------------------------------------------- rivers


def carve_rivers(elev, seed, rng, count):
    """winding rivers from foothill springs down to the sea or a lake. The
    valley around a river is graded (a bank climbs ~0.6 blocks per block),
    so a river never sits at the foot of a wall. Returns the polylines."""
    size = elev.shape[0]
    C = 4
    ce = coarse(elev, C)
    n = ce.shape[0]
    grad = np.zeros_like(ce)
    gx, gy = np.gradient(ce)
    grad = np.hypot(gx, gy)
    noise = 0.75 + 0.7 * fbm(np.arange(n)[:, None] * 0.35 + 0.0 * ce, np.arange(n)[None, :] * 0.35 + 0 * ce, seed + 31, 3)
    # cost: stay low, avoid climbing, wander
    cost = (1.0 + 0.35 * np.clip(ce, 0, None) + 5.0 * grad) * noise
    sea = ce <= 0.5
    # spring candidates: foothills 5-12 blocks up, away from the map edge
    cand = np.argwhere((ce > 5) & (ce < 12) & (np.arange(n)[:, None] > 14) & (np.arange(n)[:, None] < n - 14)
                       & (np.arange(n)[None, :] > 14) & (np.arange(n)[None, :] < n - 14))
    # lengths and spacing are in blocks, not in map fractions: the terrain's scale is the
    # same at every size, a 2048 map just has more of it
    ref = min(n, 256)
    rivers = []
    if len(cand) == 0:
        return elev, rivers
    rng.shuffle(cand)
    chosen = []
    for ci, cj in cand:
        if len(rivers) >= count:
            break
        if any(np.hypot(ci - a, cj - b) < ref * 0.22 for a, b in chosen):
            continue
        p = dijkstra(cost, [(int(ci), int(cj))], goal_mask=sea)
        if p is None or len(p) < ref * 0.15:
            continue
        chosen.append((ci, cj))
        pts = (np.array(p, np.float64) + 0.5) * C
        pts = chaikin(wiggle(resample(pts, 3.0), seed + 40 + len(rivers), amp=6.0, wavelength=70.0), 3)
        rivers.append(resample(pts, 1.0))
    # carve
    X, Y = grid(size)
    best = np.full(elev.shape, 1e9, np.float32)
    target = np.zeros(elev.shape, np.float32)
    for k, pts in enumerate(rivers):
        L = len(pts)
        for i in range(0, L):
            t = i / max(1, L - 1)
            hw = 2.2 + 5.5 * t + 1.2 * (value_noise(np.array([i / 25.0]), np.array([k * 7.0]), seed + 60)[0] - 0.5) * 2
            R = hw + 26
            x0, x1 = int(max(0, pts[i, 0] - R)), int(min(size, pts[i, 0] + R + 1))
            y0, y1 = int(max(0, pts[i, 1] - R)), int(min(size, pts[i, 1] + R + 1))
            if x0 >= x1 or y0 >= y1:
                continue
            d = np.hypot(X[x0:x1, y0:y1] - pts[i, 0], Y[x0:x1, y0:y1] - pts[i, 1])
            bank = np.clip(d - hw, 0, None) * (0.55 + 0.25 * value_noise(X[x0:x1, y0:y1] / 40.0, Y[x0:x1, y0:y1] / 40.0, seed + 61))
            sub = best[x0:x1, y0:y1]
            m = bank < sub
            sub[m] = bank[m]
            target[x0:x1, y0:y1][m] = bank[m]
    carved = np.minimum(elev, np.where(best < 1e8, target - 0.4, 1e9))
    return carved, rivers


# ---------------------------------------------------------------- biomes


def classify(elev, ridge, size, seed, th=None):
    """biome id per column; the borders are ragged on purpose: each score gets
    its own noise, so two biomes interleave in a strip instead of meeting on a line"""
    X, Y = grid(size)
    u, v = X / 512.0, Y / 512.0
    water = (elev <= 0.5).astype(np.float32)
    near_water = np.clip(blur(water, 18, 2) * 3.0, 0, 1)
    wet_far = np.clip(blur(water, 55, 2) * 2.5, 0, 1)
    T = fbm(u * 1.1 + 40, v * 1.1 + 12, seed + 80, 3) + (fbm(u * 5, v * 5, seed + 81, 3) - 0.5) * 0.18
    M = fbm(u * 1.3 + 7, v * 1.3 + 71, seed + 82, 3) * 0.75 + wet_far * 0.35 + (fbm(u * 5, v * 5, seed + 83, 3) - 0.5) * 0.18
    T = T - np.clip(elev - 8, 0, None) * 0.012 + getattr(th, "t_off", 0.0)
    M = M + getattr(th, "m_off", 0.0)
    snow_line = 35.0 + getattr(th, "snow_shift", 0.0)
    beach = getattr(th, "beach", 3.0)
    slope = slope_of(elev)
    sc = np.zeros((9,) + elev.shape, np.float32)
    sc[SNOW] = (elev - snow_line) / 5.0 + (0.25 - T) * 1.6
    sc[ROCK] = (slope - 1.5) * 1.5 + (elev - 30.0) / 14.0
    sc[BEACH] = np.where(elev < beach, near_water * 2.2 - elev * 0.3 * 3.0 / beach - 0.4, -1.0)
    sc[DESERT] = (T - 0.56) * 4.2 - (M - 0.40) * 3.0
    sc[SAVANNA] = (T - 0.46) * 2.2 - (M - 0.50) * 2.5
    sc[PLAINS] = np.full(elev.shape, 0.55, np.float32)
    sc[FOREST] = (M - 0.42) * 3.0 + 0.1
    sc[SWAMP] = np.where(elev < 5.0, (M - 0.62) * 5.0 + (3.0 - elev) * 0.15, -1.0)
    sc[TAIGA] = (0.46 - T) * 3.2 + (M - 0.35) * 1.2
    for k in range(9):
        sc[k] += (fbm(u * 14, v * 14, seed + 90 + k, 3) - 0.5) * 0.55
    for k, bias in getattr(th, "biome_bias", {}).items():
        sc[k] += bias
    biome = np.argmax(sc, axis=0).astype(np.uint8)
    # water columns keep the biome of the shore around them (used for reeds, colours of the bed)
    return biome, T, M, slope
