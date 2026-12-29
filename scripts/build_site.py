#!/usr/bin/env python3
"""Build the generator's website: a static folder any web host can serve.

    scripts/build_site.py --out /tmp/mapgen-site
    scripts/build_site.py --out /tmp/mapgen-site --serve 8765    (then open http://127.0.0.1:8765)

The page lets someone pick a setting, a size, a height and a seed, makes the map
in the browser and shows it in 3D (the viewer's engine), with the .vxl and the
.toml to download. Nothing is ported: the folder carries the `mapgen` package
itself as mapgen.zip, and Pyodide (Python and numpy compiled to WebAssembly,
fetched from its CDN by the page) runs it in a worker. So the command line tool
and the site make the same map from the same seed.

    <out>/index.html      the page             (site/index.html)
    <out>/worker.js       the worker           (site/worker.js)
    <out>/viewer.js       the 3D engine        (src/mapgen/viewer.js)
    <out>/mapgen.zip      the generator        (src/mapgen/*.py)
    <out>/favicon.svg, icons, og.png, ngmap.js, ngmap.wasm, .nojekyll, 404.html   (site/assets/)

A page opened from the disk (file://) cannot start a worker: serve the folder.
"""
import argparse
import functools
import hashlib
import http.server
import os
import shutil
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "mapgen")
SITE = os.path.join(ROOT, "site")
# render.py draws the PNG previews with Pillow, which the page never asks for
SKIP = {"render.py", "cli.py", "__main__.py"}
PAGES = (("index.html", os.path.join(SITE, "index.html")), ("worker.js", os.path.join(SITE, "worker.js")),
         ("viewer.js", os.path.join(SRC, "viewer.js")), ("404.html", os.path.join(SITE, "404.html")))


def build(out):
    """writes the site into `out`; returns its build tag (a hash of what it holds)"""
    os.makedirs(out, exist_ok=True)
    names = sorted(n for n in os.listdir(SRC) if n.endswith(".py") and n not in SKIP)
    tag = hashlib.sha256()
    with zipfile.ZipFile(os.path.join(out, "mapgen.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            with open(os.path.join(SRC, n), "rb") as f:
                data = f.read()
            tag.update(n.encode() + data)
            # a fixed date: the same sources give the same zip
            z.writestr(zipfile.ZipInfo("mapgen/" + n, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    pages = {}
    for dst, src in PAGES:
        if not os.path.exists(src):
            continue
        with open(src) as f:
            pages[dst] = f.read()
        tag.update(pages[dst].encode())
    assets = os.path.join(SITE, "assets")
    static = sorted(os.listdir(assets)) if os.path.isdir(assets) else []
    for n in static:
        with open(os.path.join(assets, n), "rb") as f:
            tag.update(n.encode() + f.read())
    tag = tag.hexdigest()[:10]
    for dst, text in pages.items():
        with open(os.path.join(out, dst), "w") as f:
            f.write(text.replace("__BUILD__", tag))        # a new build is never served from an old cache
    for n in static:
        shutil.copyfile(os.path.join(assets, n), os.path.join(out, n))
    return tag


def main():
    ap = argparse.ArgumentParser(description="build the map generator's website")
    ap.add_argument("--out", required=True, help="the folder to write (keep it outside the repository)")
    ap.add_argument("--serve", type=int, metavar="PORT", help="then serve it on 127.0.0.1:PORT until stopped")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    tag = build(out)
    size = sum(os.path.getsize(os.path.join(out, n)) for n in os.listdir(out))
    print("site written to %s (build %s, %d KB)" % (out, tag, size // 1024))
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=out)
        print("http://127.0.0.1:%d" % args.serve)
        http.server.ThreadingHTTPServer(("127.0.0.1", args.serve), handler).serve_forever()


if __name__ == "__main__":
    main()
