"""Noise and small image-processing helpers (numpy only).

Every generator in this package works in "blocks": x and y are block
coordinates, and the noise frequencies are given in cycles per 512 blocks, so
a 1024 map is a bigger *region* of the same world rather than the same world
stretched (its hills are as steep as a 512 map's).
"""

import numpy as np

U32 = np.uint32


def _hash(ix, iy, seed):
    h = (ix.astype(U32) * U32(0x27D4EB2D)) ^ (iy.astype(U32) * U32(0x165667B1)) ^ U32(seed & 0xFFFFFFFF)
    h ^= h >> U32(15)
    h *= U32(0x85EBCA6B)
    h ^= h >> U32(13)
    h *= U32(0xC2B2AE35)
    h ^= h >> U32(16)
    return (h & U32(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)


def hash3(x, y, z, seed=0):
    """a 0..1 float per integer cell (x, y, z), used for per voxel colour jitter"""
    h = (x.astype(U32) * U32(0x27D4EB2D)) ^ (y.astype(U32) * U32(0x165667B1)) ^ (z.astype(U32) * U32(0x9E3779B1)) ^ U32(seed & 0xFFFFFFFF)
    h ^= h >> U32(15)
    h *= U32(0x85EBCA6B)
    h ^= h >> U32(13)
    h *= U32(0xC2B2AE35)
    h ^= h >> U32(16)
    return (h & U32(0xFFFFFF)).astype(np.float32) / np.float32(0x1000000)


def value_noise(x, y, seed):
    """smooth value noise in 0..1 at float coordinates (any shape)"""
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)
    sx = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    sy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    v00 = _hash(ix, iy, seed)
    v10 = _hash(ix + 1, iy, seed)
    v01 = _hash(ix, iy + 1, seed)
    v11 = _hash(ix + 1, iy + 1, seed)
    a = v00 + (v10 - v00) * sx
    b = v01 + (v11 - v01) * sx
    return a + (b - a) * sy


def fbm(x, y, seed, octaves=4, gain=0.5, lac=2.0):
    """fractal noise in roughly 0..1, stretched a little so it uses the range"""
    amp = 1.0
    tot = 0.0
    out = np.zeros(np.shape(x), np.float32)
    f = 1.0
    for o in range(octaves):
        out += amp * value_noise(x * f + o * 17.31, y * f - o * 9.7, seed + o * 101)
        tot += amp
        amp *= gain
        f *= lac
    out /= tot
    return np.clip((out - 0.5) * 1.7 + 0.5, 0.0, 1.0)


def grid(size):
    """X, Y block coordinates of every column, float32, shape (size, size)"""
    a = np.arange(size, dtype=np.float32)
    return np.meshgrid(a, a, indexing="ij")


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _box1d(a, r, axis):
    n = a.shape[axis]
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(p, axis=axis, dtype=np.float64)
    hi = [slice(None)] * a.ndim
    lo = [slice(None)] * a.ndim
    hi[axis] = slice(2 * r + 1, 2 * r + 1 + n)
    lo[axis] = slice(0, n)
    return ((c[tuple(hi)] - c[tuple(lo)]) / (2 * r + 1)).astype(np.float32)


def blur(a, r, passes=2):
    """separable box blur repeated `passes` times (about a gaussian)"""
    r = int(max(1, r))
    out = a.astype(np.float32)
    for _ in range(passes):
        out = _box1d(_box1d(out, r, 0), r, 1)
    return out


def slope_of(h):
    """steepest drop to a neighbour, in blocks per block (8 neighbours)"""
    best = np.zeros_like(h)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        d = np.abs(h - np.roll(np.roll(h, dx, 0), dy, 1))
        if dx and dy:
            d = d * 0.7071
        best = np.maximum(best, d)
    return best
