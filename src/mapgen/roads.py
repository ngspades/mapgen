"""Where the settlements go, and the roads, bridges and tunnels between them."""

import numpy as np

from .noise import blur, fbm, grid, smoothstep
from .terrain import SNOW, ROCK, SWAMP, BEACH, chaikin, coarse, dijkstra, resample, wiggle

BRIDGE_FLAG = 1
TUNNEL_FLAG = 2


class Site:
    def __init__(self, kind, x, y, radius, elev):
        self.kind = kind
        self.x = int(x)
        self.y = int(y)
        self.radius = radius
        self.elev = elev
        self.score = 0.0
        self.link = True        # roads are routed to it
        self.name = kind

    def __repr__(self):
        return "Site(%s %d,%d r%d e%d)" % (self.kind, self.x, self.y, self.radius, self.elev)


COLOSSEUM_RADIUS = 94          # the level ground round the arena: its long half axis and the foot of its stands


class Road:
    def __init__(self, pts, r, flags, hw, kind):
        self.pts = pts          # (N, 2) float block coordinates, 1 block apart
        self.r = r              # (N,) surface elevation (blocks above water)
        self.flags = flags      # (N,) 0 ground, 1 bridge, 2 tunnel
        self.hw = hw            # half width
        self.kind = kind        # "highway" | "road" | "track"


# ---------------------------------------------------------------- sites


def pick_sites(elev, biome, slope, size, rng, want_villages, th=None, prefer=None, colosseum=False):
    water = (elev <= 0.5).astype(np.float32)
    S = size
    X, Y = grid(S)
    edge = np.minimum(np.minimum(X, S - 1 - X), np.minimum(Y, S - 1 - Y))
    bad_biome = (biome == SNOW) | (biome == ROCK) | (biome == SWAMP) | (biome == BEACH)

    def suitability(R, lo, hi, maxslope):
        ok = ((elev >= lo) & (elev <= hi) & (slope < maxslope) & ~bad_biome).astype(np.float32)
        frac = blur(ok, R, 2)
        wet = blur(water, R, 2)
        return frac - wet * 3.0

    sites = []
    # ---- the city: flat, dry, mid-height ground, central, a river nearby is a plus
    Rc = int(70 * (S / 512.0) ** 0.5 * getattr(th, "city_radius", 1.0))
    sc = suitability(Rc, 5, 32, 1.9)
    rivernear = blur(water, 110, 2)
    central = 1.0 - np.hypot(X - S / 2, Y - S / 2) / (S * 0.5)
    score = sc + 0.35 * np.clip(rivernear * 4, 0, 1) + 0.25 * central
    if prefer is not None:
        score = score + prefer
    score[edge < Rc + 50] = -9
    i = np.unravel_index(np.argmax(score), score.shape)
    city = Site("city", i[0], i[1], Rc + 20, 18)
    city.score = float(sc[i])
    sites.append(city)

    # ---- the two team bases: far apart (>= 250 blocks), clear of the city
    Rb = 44
    sb = suitability(Rb, 6, 30, 1.6)
    sb[edge < Rb + 24] = -9
    cand = []
    flat = sb.copy()
    for _ in range(60):
        j = np.unravel_index(np.argmax(flat), flat.shape)
        if flat[j] < 0.55:
            break
        cand.append((j[0], j[1], float(flat[j])))
        x0, x1 = max(0, j[0] - 60), min(S, j[0] + 60)
        y0, y1 = max(0, j[1] - 60), min(S, j[1] + 60)
        flat[x0:x1, y0:y1] = -9
    best, pair = -1.0, None
    mind = 250.0 * (S / 512.0) ** 0.5
    for a in range(len(cand)):
        for b in range(a + 1, len(cand)):
            ax, ay, sa = cand[a]
            bx, by, sbb = cand[b]
            d = np.hypot(ax - bx, ay - by)
            if np.hypot(ax - city.x, ay - city.y) < city.radius + 60 or np.hypot(bx - city.x, by - city.y) < city.radius + 60:
                continue
            val = min(d, 480) * 0.01 + min(sa, sbb) * 2.0 + (1.0 if d >= mind else -3.0)
            if val > best:
                best, pair = val, (cand[a], cand[b])
    if pair is None:
        # fall back to anywhere far from the city, however rough
        pts = [(x, y) for x, y, _ in cand] or [(S // 5, S // 5), (S * 4 // 5, S * 4 // 5)]
        pts.sort(key=lambda p: -np.hypot(p[0] - city.x, p[1] - city.y))
        pair = ((pts[0][0], pts[0][1], 0), (pts[-1][0], pts[-1][1], 0))
    for k, (x, y, sco) in enumerate(pair):
        b = Site("base%d" % (k + 1), x, y, Rb, int(np.clip(np.median(elev[x - 8:x + 9, y - 8:y + 9]), 12, 24)))
        b.score = float(sco)
        sites.append(b)

    if colosseum:
        # the giant arena wants level ground of its own, a good way from everything
        Rk = COLOSSEUM_RADIUS
        sk = suitability(Rk - 14, 3, 28, 1.7)
        sk[edge < Rk + 30] = -9
        for s in sites:
            r = s.radius + Rk + 20
            x0, x1 = int(max(0, s.x - r)), int(min(S, s.x + r))
            y0, y1 = int(max(0, s.y - r)), int(min(S, s.y + r))
            sk[x0:x1, y0:y1] = -9
        j = np.unravel_index(np.argmax(sk), sk.shape)
        if sk[j] >= 0.25:
            e = int(np.clip(np.median(elev[j[0] - 12:j[0] + 13, j[1] - 12:j[1] + 13]), 5, 24))
            sites.append(Site("colosseum", j[0], j[1], Rk, e))

    # ---- villages and farms, spread out
    Rv = 30
    sv = suitability(Rv, 4, 26, 1.6)
    sv[edge < Rv + 20] = -9
    for k in range(want_villages):
        for s in sites:
            r = s.radius + Rv + 55
            x0, x1 = int(max(0, s.x - r)), int(min(S, s.x + r))
            y0, y1 = int(max(0, s.y - r)), int(min(S, s.y + r))
            sv[x0:x1, y0:y1] = -9
        j = np.unravel_index(np.argmax(sv), sv.shape)
        if sv[j] < 0.5:
            break
        kinds = getattr(th, "kinds", ("village", "village", "farm"))
        kind = kinds[k % len(kinds)]
        if kind == "harbor" and blur(water, 40, 1)[j] <= 0.04:
            kind = "village"
        if kind == "village" and getattr(th, "harbors", True) and blur(water, 40, 1)[j] > 0.04 and k % 2 == 0:
            kind = "harbor"
        e = int(np.clip(np.median(elev[j[0] - 8:j[0] + 9, j[1] - 8:j[1] + 9]), 4, 24))
        sites.append(Site(kind, j[0], j[1], Rv + (6 if kind == "village" else 0), e))
    return sites


def flatten_sites(elev, sites, seed):
    """level the ground under each site, falling back to the terrain over a
    ragged ring (the ring's radius is noisy, so it is never a circle)"""
    S = elev.shape[0]
    X, Y = grid(S)
    out = elev.copy()
    fixed = np.zeros(elev.shape, bool)
    n = fbm(X / 40.0, Y / 40.0, seed + 150, 3)
    for s in sites:
        R = s.radius
        ring = 22
        x0, x1 = int(max(0, s.x - R - ring - 12)), int(min(S, s.x + R + ring + 12))
        y0, y1 = int(max(0, s.y - R - ring - 12)), int(min(S, s.y + R + ring + 12))
        d = np.hypot(X[x0:x1, y0:y1] - s.x, Y[x0:x1, y0:y1] - s.y)
        # the noise only pushes the ring outwards: the level ground is never smaller
        # than the site, so nothing built at its edge hangs over the slope
        d = d * (1.0 - 0.30 * n[x0:x1, y0:y1])
        w = 1.0 - smoothstep(R, R + ring, d)
        sub = out[x0:x1, y0:y1]
        out[x0:x1, y0:y1] = sub * (1 - w) + s.elev * w
        fixed[x0:x1, y0:y1] |= w > 0.999
    return out, fixed


# ---------------------------------------------------------------- roads


def _moving_avg(a, win):
    k = np.ones(win) / win
    p = np.pad(a, (win // 2, win // 2), mode="edge")
    return np.convolve(p, k, mode="valid")[: len(a)]


def _limit_slope(r, lim, passes=6, pin=None):
    """no step between samples steeper than lim; samples in `pin` keep their value"""
    r = r.copy()
    free = np.ones(len(r), bool) if pin is None else ~pin
    for _ in range(passes):
        for i in range(1, len(r)):
            if free[i]:
                r[i] = min(r[i], r[i - 1] + lim) if r[i] > r[i - 1] else max(r[i], r[i - 1] - lim)
        for i in range(len(r) - 2, -1, -1):
            if free[i]:
                r[i] = min(r[i], r[i + 1] + lim) if r[i] > r[i + 1] else max(r[i], r[i + 1] - lim)
    return r


def profile(pts, elev, fixed=None):
    """the road's surface along its samples. Where it crosses levelled ground
    (`fixed`: a town, a base) it lies exactly on that ground, so it meets the
    streets at their own height instead of cutting a ramp through them"""
    S = elev.shape[0]
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, S - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, S - 1)
    g = elev[xi, yi].astype(np.float64)
    N = len(g)
    water = g <= 0.7
    idx = np.arange(N)
    gi = g.copy()
    if water.all():
        gi[:] = 4.0
    elif water.any():
        gi[water] = np.interp(idx[water], idx[~water], g[~water])
    r = _moving_avg(gi, 25)
    pin = None
    if fixed is not None:
        pin = fixed[xi, yi] & ~water
        r[pin] = g[pin]
    r = _limit_slope(r, 0.34, pin=pin)
    flags = np.zeros(N, np.uint8)
    # bridges: over water (a few blocks beyond the shore on each side), and viaducts over deep gaps
    wd = water.copy()
    for k in range(1, 5):
        wd[:-k] |= water[k:]
        wd[k:] |= water[:-k]
    gap = (r - gi) > 6.0
    br = wd | gap
    if br.any():
        r2 = r.copy()
        r2[wd] = np.maximum(r[wd], 3.2)  # clear the water
        r2 = _limit_slope(r2, 0.34, pin=pin)
        r = r2
        flags[br] = BRIDGE_FLAG
    # tunnels: ground far above the road for a good stretch, and high enough to hold one
    tun = ((gi - r) > 7.0) & (gi > 13.0) & ~br
    # drop spans shorter than 8 samples
    i = 0
    while i < N:
        if tun[i]:
            j = i
            while j < N and tun[j]:
                j += 1
            if j - i < 8:
                tun[i:j] = False
            else:
                tun[max(0, i - 3):j + 3] = True
            i = j
        else:
            i += 1
    flags[tun & (flags == 0)] = TUNNEL_FLAG
    return r, flags, gi


def route(elev, a, b, claim_coarse, rng, seed, wet_cost=13.0):
    """cheapest path between two points, preferring flat, dry ground and the
    roads that already exist; returns 1-block-spaced points or None"""
    C = 4
    ce = coarse(elev, C)
    n = ce.shape[0]
    gx, gy = np.gradient(ce)
    grad = np.hypot(gx, gy)
    cost = 1.0 + 7.0 * grad ** 1.5 + np.clip(ce - 24.0, 0, None) * 0.5
    cost = np.where(ce <= 0.7, cost + wet_cost, cost)
    cost = np.where(claim_coarse > 0, np.minimum(cost, 0.55), cost)
    cost *= 0.85 + 0.3 * fbm(np.arange(n)[:, None] * 0.3 + 0.0 * ce, np.arange(n)[None, :] * 0.3 + 0.0 * ce, seed + 170, 2)
    st = (int(a[0] // C), int(a[1] // C))
    go = (int(b[0] // C), int(b[1] // C))
    st = (min(max(st[0], 0), n - 1), min(max(st[1], 0), n - 1))
    go = (min(max(go[0], 0), n - 1), min(max(go[1], 0), n - 1))
    p = dijkstra(cost, [st], goal=go)
    if p is None:
        return None
    pts = (np.array(p, np.float64) + 0.5) * C
    pts[0] = a
    pts[-1] = b
    pts = chaikin(resample(pts, 3.0), 3)
    return resample(wiggle(pts, seed + int(a[0]) + int(b[1]), amp=2.5, wavelength=45.0), 1.0)


def grade(elev, top_mat, road, pts_r, flags, hw, mat_id, line_mat, claim, strength=1.0, fixed=None):
    """pull the terrain along the road to the road's profile and paint it"""
    S = elev.shape[0]
    best = np.zeros(elev.shape, np.float32)
    tgt = elev.copy()
    X, Y = grid(S)
    N = len(pts_r)
    fall = 7.0
    for i in range(N):
        if flags[i] != 0:
            continue
        px, py = road[i]
        R = hw + fall + 1
        x0, x1 = int(max(0, px - R)), int(min(S, px + R + 1))
        y0, y1 = int(max(0, py - R)), int(min(S, py + R + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        d = np.hypot(X[x0:x1, y0:y1] - px, Y[x0:x1, y0:y1] - py)
        w = 1.0 - smoothstep(hw + 0.5, hw + fall, d)
        sub = best[x0:x1, y0:y1]
        m = w > sub
        sub[m] = w[m]
        tgt[x0:x1, y0:y1][m] = pts_r[i]
    if fixed is not None:
        best[fixed] = 0.0                     # a town's or base's level ground is not re-graded
    elev[:] = elev + (tgt - elev) * np.clip(best, 0, 1) * strength
    # paint the surface and claim it (the claim keeps trees off the road)
    for i in range(N):
        px, py = road[i]
        R = hw + 3
        x0, x1 = int(max(0, px - R)), int(min(S, px + R + 1))
        y0, y1 = int(max(0, py - R)), int(min(S, py + R + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        d = np.hypot(X[x0:x1, y0:y1] - px, Y[x0:x1, y0:y1] - py)
        claim[x0:x1, y0:y1][d <= hw + 2.5] = np.maximum(claim[x0:x1, y0:y1][d <= hw + 2.5], 1)
        if flags[i] != 0:
            continue
        pm = d <= hw
        top_mat[x0:x1, y0:y1][pm] = mat_id
        if line_mat is not None and (i // 4) % 2 == 0:
            top_mat[x0:x1, y0:y1][d <= 0.6] = line_mat


def connect(sites, elev, rng, seed):
    """a road network: the city to everything, plus a ring so no place is a dead end"""
    S = elev.shape[0]
    claim_c = np.zeros((S // 4, S // 4), np.uint8)
    edges = []
    sites = [s for s in sites if s.link]
    city = sites[0]
    others = sites[1:]
    for s in others:
        edges.append((city, s))
    # connect each site to its nearest neighbour too (not only through the city)
    for s in others:
        near = sorted((t for t in sites if t is not s), key=lambda t: np.hypot(t.x - s.x, t.y - s.y))
        for t in near[:2]:
            if (t, s) not in edges and (s, t) not in edges and np.hypot(t.x - s.x, t.y - s.y) < S * 0.55:
                edges.append((s, t))
    roads = []
    for a, b in sorted(edges, key=lambda e: np.hypot(e[0].x - e[1].x, e[0].y - e[1].y)):
        pts = route(elev, (a.x, a.y), (b.x, b.y), claim_c, rng, seed)
        if pts is None or len(pts) < 8:
            continue
        for p in pts[::2]:
            ci, cj = int(p[0] // 4), int(p[1] // 4)
            claim_c[max(0, ci - 1):ci + 2, max(0, cj - 1):cj + 2] = 1
        main = a.kind == "city" or b.kind == "city"
        roads.append((pts, "highway" if main else "road"))
    return roads
