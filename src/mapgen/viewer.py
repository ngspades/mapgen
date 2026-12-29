"""A 3D viewer of a generated map: one self-contained HTML file.

`write(world, path, ...)` puts every voxel face that is open to the air (its
place and its colour, 8 bytes, gzipped and base64'd) into a page that draws
them with WebGL 2: drag to turn the map, the wheel or a pinch to zoom, the
right button (or two fingers, or shift) to move over it, a button a place to
jump there. No server, no library and no network: open the file in a browser.
"""

import base64
import gzip
import json
import os

import numpy as np

from . import voxels as V
from .noise import fbm, hash3

REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("z", "u1"), ("r", "u1"), ("g", "u1"), ("b", "u1")])


LOD_FOR = {512: 1, 1024: 1, 2048: 2}       # a 2048 map is drawn from blocks of 2 x 2 x 2 unless asked otherwise
CHUNK = 64                                  # columns of x handled at a time: the temporaries stay small at any size


def auto_lod(size):
    return LOD_FOR.get(size, 1)


def coarse_mat(mat, k):
    """the map as cells of k x k x k blocks: a cell is solid when any of its blocks is, and is
    made of the top-most one (the one a viewer from above sees). Worked on a slab of x at a time."""
    if k == 1:
        return mat
    X, Y, Z = mat.shape
    out = np.zeros((X // k, Y // k, Z // k), np.uint8)
    for x0 in range(0, X, CHUNK * k):
        x1 = min(X, x0 + CHUNK * k)
        cell = np.zeros(((x1 - x0) // k, Y // k, Z // k), np.uint8)
        for dz in range(k - 1, -1, -1):              # the lowest z (the highest block) is written last, so it wins
            for dx in range(k):
                for dy in range(k):
                    sub = mat[x0 + dx:x1:k, dy::k, dz::k]
                    np.copyto(cell, sub, where=sub > 0)
        out[x0 // k:x1 // k] = cell
    return out


def faces(world, seed=0, lod=1):
    """the open faces by direction (top, bottom, +x, -x, +y, -y), each an array of REC. With lod > 1
    the faces of the map drawn in cells of lod blocks, their places in cells"""
    mat = coarse_mat(world.mat, lod)
    Sx, Sy, D = mat.shape
    a = np.arange(Sx, dtype=np.float32) * lod / 37.0
    patch = fbm(*np.meshgrid(a, a, indexing="ij"), seed + 500, 3)
    parts = [[] for _ in range(6)]
    for x0 in range(0, Sx, CHUNK):
        x1 = min(Sx, x0 + CHUNK)
        lo, hi = max(0, x0 - 1), min(Sx, x1 + 1)         # one column of the neighbours on each side
        solid = mat[lo:hi] > 0
        air = ~solid

        def shifted(axis, step):
            out = np.ones_like(solid)                     # beyond the map: air
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if step > 0:
                dst[axis], src[axis] = slice(0, -1), slice(1, None)
            else:
                dst[axis], src[axis] = slice(1, None), slice(0, -1)
            out[tuple(dst)] = air[tuple(src)]
            return out

        masks = [solid & shifted(2, -1), solid & shifted(2, 1), solid & shifted(0, 1), solid & shifted(0, -1),
                 solid & shifted(1, 1), solid & shifted(1, -1)]
        masks[1][:, :, -1] = False                        # nobody looks at the map from below
        for d, m in enumerate(masks):
            xs, ys, zs = np.nonzero(m[x0 - lo:x1 - lo])
            xs = xs + x0
            mi = mat[xs, ys, zs]
            j = V.JIT_ARR[mi][:, None]
            col = V.PAL_ARR[mi] * np.where(j > 0, 0.93 + 0.14 * patch[xs, ys][:, None], 1.0)
            col += (hash3(xs, ys, zs, seed)[:, None] - 0.5) * 2.0 * j
            col[mi == V.WATER] = (40, 100, 158)
            col = np.clip(col, 0, 255).astype(np.uint8)
            rec = np.empty(len(xs), REC)
            rec["x"], rec["y"], rec["z"] = xs, ys, zs
            rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
            parts[d].append(rec)
    return [np.concatenate(p) if p else np.empty(0, REC) for p in parts]


def pack(world, title="Map", places=(), seed=0, sky=(150, 190, 230), lod=0):
    """what a page needs to show a world: (meta, the faces' bytes, the six directions in a row).
    lod 0 picks the detail by the map's size"""
    lod = lod or auto_lod(world.size)
    parts = faces(world, seed, lod)
    raw = b"".join(p.tobytes() for p in parts)
    meta = dict(title=title, size=world.size, water=V.WATER_Z, height=V.DEPTH, scale=lod, counts=[int(len(p)) for p in parts],
                places=[dict(name=n, x=int(x), y=int(y), h=int(h)) for n, x, y, h in places],
                sky=[c / 255.0 for c in sky])
    return meta, raw


def write(world, path, title="Map", places=(), seed=0, sky=(150, 190, 230), lod=0):
    """places: (name, x, y, elevation) to offer as buttons. Returns (faces, bytes of the file)."""
    meta, raw = pack(world, title, places, seed, sky, lod)
    data = base64.b64encode(gzip.compress(raw, 6)).decode("ascii")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer.js")) as f:
        engine = f.read()              # the drawing and the camera, shared with the generator's site
    html = (PAGE.replace("__TITLE__", title).replace("__ENGINE__", engine).replace("__META__", json.dumps(meta))
            .replace("__DATA__", data))
    with open(path, "w") as f:
        f.write(html)
    return sum(meta["counts"]), len(html)


LABELS = {"city": "City", "base1": "Base 1", "base2": "Base 2", "village": "Village", "farm": "Farm",
          "harbor": "Harbour", "castle": "Castle", "temple": "Temple", "summit": "Christ the Redeemer"}


def places_of(gen):
    """the places of a generated world worth a button: its sites and landmarks"""
    out, seen = [], {}
    for s in gen.sites:
        if s.kind not in LABELS:
            continue
        seen[s.kind] = seen.get(s.kind, 0) + 1
        many = sum(1 for q in gen.sites if q.kind == s.kind) > 1
        out.append((LABELS[s.kind] + (" %d" % seen[s.kind] if many else ""), s.x, s.y, max(2, int(gen.elev[s.x, s.y]))))
    if "sugarloaf" in gen.marks:
        x, y = gen.marks["sugarloaf"]
        out.append(("Sugarloaf", x, y, 30))
    sk = getattr(gen, "skyline", {})
    if "hq" in sk:
        x, y, h, _ = sk["hq"]
        out.append(("NGSPADES Tower", x, y, h))
    if "colosseum" in sk:
        x, y, h = sk["colosseum"]
        out.append(("Colosseum", x, y, h + 20))
    info = getattr(gen, "rio_info", {})
    if info.get("favela"):
        x, y = info["favela"]
        out.append(("Favela", x, y, max(2, int(gen.elev[x, y]))))
    return out


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: #9bbfe6; font: 14px/1.4 system-ui, sans-serif; color: #f4f1e8; }
  canvas { display: block; width: 100%; height: 100%; touch-action: none; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .panel { position: fixed; left: 12px; top: 12px; max-width: min(360px, calc(100vw - 24px)); background: rgba(24, 28, 34, .78);
           border-radius: 10px; padding: 10px 12px; backdrop-filter: blur(6px); max-height: calc(100vh - 80px); overflow-y: auto; }
  h1 { font-size: 16px; margin: 0 0 2px; }
  .sub { opacity: .75; font-size: 12px; }
  .places { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  button { font: inherit; font-size: 12px; color: inherit; background: rgba(255, 255, 255, .12); border: 1px solid rgba(255, 255, 255, .22);
           border-radius: 6px; padding: 4px 9px; cursor: pointer; }
  button:hover, button:focus-visible { background: rgba(255, 255, 255, .26); outline: none; }
  .help { position: fixed; left: 12px; bottom: 12px; background: rgba(24, 28, 34, .70); border-radius: 8px; padding: 6px 10px; font-size: 12px; }
  #msg { position: fixed; inset: 0; display: grid; place-items: center; font-size: 18px; pointer-events: none; text-shadow: 0 1px 4px #000; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<div class="panel">
  <h1 id="title"></h1>
  <div class="sub" id="sub"></div>
  <div class="places" id="places"></div>
</div>
<div class="help">Drag: turn &nbsp;·&nbsp; Wheel or pinch: zoom &nbsp;·&nbsp; Right drag, Shift + drag or two fingers: move &nbsp;·&nbsp; WASD / arrows: move &nbsp;·&nbsp; Q E: turn</div>
<div id="msg">Loading the map…</div>
<script>
__ENGINE__
const META = __META__;
const DATA = "__DATA__";
const msg = document.getElementById('msg');
document.getElementById('title').textContent = META.title;

async function start() {
  const view = createMapView(document.getElementById('c'), t => { msg.textContent = t; });
  if (!view) return;
  let bytes;
  try {
    const res = await fetch('data:application/octet-stream;base64,' + DATA);
    bytes = new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  } catch (e) { msg.textContent = 'Could not unpack the map: ' + e.message; return; }
  const total = view.load(META, bytes);
  document.getElementById('sub').textContent = META.size + ' x ' + META.size + ' blocks · ' + total.toLocaleString() + ' faces';
  const box = document.getElementById('places');
  for (const p of [{name: 'Whole map', whole: true}].concat(META.places)) {
    const b = document.createElement('button');
    b.textContent = p.name;
    b.onclick = () => p.whole ? view.whole() : view.goTo(p);
    box.appendChild(b);
  }
  msg.textContent = '';
}
start();
</script>
</body>
</html>
"""
