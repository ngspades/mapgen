"""Pictures of a generated world (PIL): a shaded top view and an isometric view."""

import numpy as np
from PIL import Image

from . import voxels as V


def _tops(world):
    mat = world.mat
    solid = mat > 0
    top = np.argmax(solid, axis=2)
    m = np.take_along_axis(mat, top[..., None], axis=2)[..., 0]
    return top, m


def top_view(world, scale=1):
    S = world.size
    top, m = _tops(world)
    col = V.PAL_ARR[m].copy()
    h = (V.WATER_Z - top).astype(np.float32)
    gx, gy = np.gradient(h)
    shade = np.clip(0.82 + (-gx - gy) * 0.16, 0.45, 1.25)
    col *= shade[..., None]
    col[top >= V.WATER_Z] = (36, 92, 150)
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8).swapaxes(0, 1))
    return im if scale == 1 else im.resize((S * scale, S * scale), Image.NEAREST)


def iso_view(world, width=1600, step=None, box=None, zoom=1):
    """isometric picture of the whole map or of `box` = (x0, y0, x1, y1), seen
    from the south-east. Every voxel face that is open to the air is drawn, its
    top in its own colour and its side darker, back to front: what an eave, a
    balcony or a tree's crown overhangs is still seen under it. `zoom`
    multiplies the size of a block in pixels."""
    S = world.size
    if box is None:
        box = (0, 0, S, S)
    bx0, by0, bx1, by1 = box
    step = step or (2 if (bx1 - bx0) > 600 else 1)
    mat = world.mat[bx0:bx1:step, by0:by1:step, :]
    solid = mat > 0
    nx, ny, D = solid.shape
    above = np.zeros_like(solid)
    above[:, :, 1:] = solid[:, :, :-1]
    front_x = np.zeros_like(solid)
    front_x[:-1] = solid[1:]
    front_y = np.zeros_like(solid)
    front_y[:, :-1] = solid[:, 1:]
    k = 0.9 * zoom
    cs = max(2, int(zoom * 2))
    hp = max(1, int(np.ceil(k)))
    Wpx = (nx + ny) * zoom + cs + 8
    Hpx = int((nx + ny) * 0.5 * zoom + D * k + cs + hp + 12)
    canvas = np.zeros((Hpx, Wpx, 3), np.uint8)
    canvas[:] = (170, 205, 235)

    def cells(mask, is_top):
        xs, ys, zs = np.nonzero(mask)
        col = V.PAL_ARR[mat[xs, ys, zs]].copy()
        if is_top:
            col[mat[xs, ys, zs] == V.WATER] = (36, 92, 150)
        else:
            col *= 0.66
        sx = ((xs - ys) + ny) * zoom
        ya = ((xs + ys) * 0.5 * zoom + zs * k).astype(np.int64) + (0 if is_top else cs - 1)
        return (xs + ys) * 2 + (1 if is_top else 0), sx, ya, np.clip(col, 0, 255).astype(np.uint8)

    sides = cells(solid & ~(front_x & front_y), False)
    tops = cells(solid & ~above, True)
    # one ordered list of pixel writes: far diagonals first, a column's sides before its tops
    keys, rows, cols, cc = [], [], [], []
    for h, (key, sx, ya, col) in ((hp, sides), (cs, tops)):
        dy, dx = np.meshgrid(np.arange(h), np.arange(cs), indexing="ij")
        dy, dx = dy.ravel(), dx.ravel()
        n = len(dy)
        keys.append(np.repeat(key, n))
        rows.append((ya[:, None] + dy[None, :]).ravel())
        cols.append((sx[:, None] + dx[None, :]).ravel())
        cc.append(np.repeat(col, n, axis=0))
    keys, rows, cols, cc = np.concatenate(keys), np.concatenate(rows), np.concatenate(cols), np.concatenate(cc)
    order = np.argsort(keys, kind="stable")
    rows, cols, cc = rows[order], cols[order], cc[order]
    ok = (rows >= 0) & (rows < Hpx) & (cols >= 0) & (cols < Wpx)
    # a later write to the same pixel must win: keep each pixel's last write
    flat = rows[ok] * Wpx + cols[ok]
    cc = cc[ok]
    last = np.full(Hpx * Wpx, -1, np.int64)
    last[flat] = np.arange(len(flat))
    hit = last >= 0
    canvas.reshape(-1, 3)[hit] = cc[last[hit]]
    im = Image.fromarray(canvas)
    return im.resize((width, int(Hpx * width / Wpx)), Image.LANCZOS) if width else im


def section(world, axis, index, a0, a1, scale=8):
    """a cut through the world: the plane y = index (axis 'y', x runs across)
    or x = index (axis 'x'), cells a0..a1 along the other axis, z from the sky
    down to the water; every voxel is one scale x scale square"""
    m = world.mat[a0:a1, index, :] if axis == "y" else world.mat[index, a0:a1, :]
    col = V.PAL_ARR[m].astype(np.float32)           # (n, 64, 3)
    img = np.zeros((m.shape[1], m.shape[0], 3), np.float32)
    img[:] = (170, 205, 235)
    solid = (m > 0).T
    c = col.transpose(1, 0, 2)
    img[solid] = c[solid]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return im.resize((m.shape[0] * scale, m.shape[1] * scale), Image.NEAREST)


def elevation(world, x0, x1, y0, y1, z0=0, z1=None, scale=8, facing="y"):
    """an orthographic view of the box from its low-y side (facing 'y') or low-x
    side (facing 'x'): every pixel is the first solid voxel along the line of
    sight, darker the deeper it is. Shows facades as they are: windows,
    bands, awnings, balconies."""
    z1 = V.DEPTH if z1 is None else z1
    sub = world.mat[x0:x1, y0:y1, z0:z1]
    if facing == "x":
        sub = sub.transpose(1, 0, 2)
    solid = sub > 0
    first = np.argmax(solid, axis=1)                       # (across, z)
    has = solid.any(axis=1)
    a_idx = np.arange(sub.shape[0])[:, None]
    z_idx = np.arange(sub.shape[2])[None, :]
    m = sub[a_idx, first, z_idx]
    # darker by every cell behind the nearest face, so a window (you see the room's
    # back wall through it) reads as a dark opening in a lit wall
    dmin = int(first[has].min()) if has.any() else 0
    shade = np.clip(1.0 - 0.07 * (first - dmin), 0.35, 1.0)
    col = V.PAL_ARR[m] * shade[..., None]
    col[~has] = (170, 205, 235)
    img = np.clip(col, 0, 255).astype(np.uint8).transpose(1, 0, 2)  # rows: z (sky at the top)
    im = Image.fromarray(img)
    return im.resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
