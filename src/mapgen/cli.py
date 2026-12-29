"""The command line: `mapgen --seed 7 --size 1024 --height 128 --theme rio`.

Writes a map folder:

    <out>/<Name>/<Name>.vxl    the map
    <out>/<Name>/<Name>.toml   its size, modes and the two spawn rectangles
    <out>/<Name>/preview.png   a top view     (and iso.png, an isometric view)
    <out>/<Name>/viewer.html   the map in 3D in a browser: turn it, zoom, jump to a place

Needs numpy; Pillow for the two pictures. The VXL can also be checked with the
server repository's `maplib.py` (--maplib, or $MAPGEN_MAPLIB): the server trusts a
map's size from its .toml, so a file that does not walk to its exact end must
never land in a maps folder.
"""
import argparse
import os
import subprocess
import sys

from . import SIZES, HEIGHTS, __version__


def find_maplib(explicit=None):
    """the folder that holds the server repository's maplib.py, or None"""
    for cand in (explicit, os.environ.get("MAPGEN_MAPLIB")):
        if cand:
            cand = os.path.abspath(cand)
            if os.path.isfile(os.path.join(cand, "maplib.py")):
                return cand
            if os.path.isfile(cand) and os.path.basename(cand) == "maplib.py":
                return os.path.dirname(cand)
            sys.exit("maplib.py not found in %s" % cand)
    return None


def build_parser():
    ap = argparse.ArgumentParser(prog="mapgen", description="generate an Ace of Spades world map and its toml")
    ap.add_argument("--seed", type=int, default=1, help="the first seed to try (the one kept is in the name)")
    ap.add_argument("--size", type=int, default=512, choices=SIZES, help="the map's side in blocks")
    ap.add_argument("--height", type=int, default=64, choices=HEIGHTS,
                    help="the map's layers: 128 is the same land with 64 more layers of sky for skyscrapers and a colosseum")
    ap.add_argument("--theme", default="temperate",
                    help="temperate (default), middle_east, farm, asia, europe or rio")
    ap.add_argument("--name", help="the map's name and folder (default <Theme>_<size>_<seed>)")
    ap.add_argument("--out", default="generated-maps", help="where the map folder goes (default ./generated-maps)")
    ap.add_argument("--villages", type=int, help="villages and farms besides the city and the bases")
    ap.add_argument("--tries", type=int, default=16, help="seeds to try before giving up on a good layout")
    ap.add_argument("--no-preview", action="store_true", help="do not write preview.png and iso.png (the only part that needs Pillow)")
    ap.add_argument("--no-viewer", action="store_true", help="do not write viewer.html, the 3D view of the map")
    ap.add_argument("--lod", type=int, choices=(0, 1, 2, 4), default=0,
                    help="the 3D view's detail: 1 is every block, 2 and 4 merge blocks (default: 1, and 2 on a 2048 map)")
    ap.add_argument("--maplib", help="the server repository's tools folder, to check the VXL with its reader")
    ap.add_argument("--ngmap", action="store_true", help="also write the .ngmap (needs --maplib)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--version", action="version", version="mapgen " + __version__)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    from . import export, themes
    from .generate import generate

    log = (lambda m: None) if args.quiet else print
    try:
        theme = themes.get(args.theme)
    except KeyError as e:
        sys.exit(str(e.args[0]))
    try:
        g, seed, rep = generate(args.size, args.seed, args.tries, args.villages, log, theme, args.height)
    except RuntimeError:
        sys.exit("no seed from %d to %d gave a good layout" % (args.seed, args.seed + args.tries - 1))
    world = g.world
    g.step("on foot from the first base: %s" % ", ".join(
        "%s %s" % (k, "yes" if v else "NO") for k, v in rep["foot"].items() if not k.startswith("_")))
    g.step("open ground (walkable on foot): %.0f%% of the map" % (rep["foot"]["_open_fraction"] * 100))

    name = args.name or export.map_name(theme, args.size, seed, args.height)
    folder = os.path.normpath(os.path.join(args.out, name))
    os.makedirs(folder, exist_ok=True)
    vxl = os.path.join(folder, name + ".vxl")
    n = world.write_vxl(vxl, seed)
    g.step("wrote %s (%.1f MB)" % (vxl, n / 1e6))
    with open(os.path.join(folder, name + ".toml"), "w") as f:
        f.write(export.toml_text(name, theme, seed, args.size, g.spawns(), args.height))

    mp = find_maplib(args.maplib)
    if mp:
        sys.path.insert(0, mp)
        import maplib
        with open(vxl, "rb") as f:
            masks = maplib.solid_masks(f.read(), args.size, args.size, args.height)
        if masks is None:
            sys.exit("the VXL does not walk to its exact end: it was NOT accepted (%s)" % vxl)
        g.step("VXL checked with maplib: ok")
        if args.ngmap:
            try:
                cli = maplib.ensure_cli()
            except Exception as e:
                sys.exit("could not build the server's ngmap_cli (needs cmake, a C++ compiler and the "
                         "server repository's submodules): %s" % e)
            out = os.path.join(folder, name + ".ngmap")
            part = os.path.join(folder, name + ".part.ngmap")
            r = subprocess.run([cli, "encode", vxl, part, "100", str(args.size), str(args.size), str(args.height)], capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit("ngmap encode failed: " + r.stderr[-400:])
            os.replace(part, out)
            g.step("wrote %s" % out)
    elif args.ngmap:
        sys.exit("--ngmap needs --maplib (the server repository's tools folder)")
    else:
        g.step("the VXL was not checked with the server's reader (--maplib)")

    if not args.no_preview:
        try:
            from . import render
        except ImportError:
            g.step("Pillow is not installed: no preview.png and iso.png (pip install 'mapgen[images]')")
        else:
            render.top_view(world).save(os.path.join(folder, "preview.png"))
            render.iso_view(world, width=1800).save(os.path.join(folder, "iso.png"))
            g.step("pictures written")
    if not args.no_viewer:
        from . import viewer
        n, size = viewer.write(world, os.path.join(folder, "viewer.html"), name, viewer.places_of(g), seed, theme.fog,
                               lod=args.lod)
        g.step("viewer.html written: %d faces, %.1f MB (open it in a browser)" % (n, size / 1e6))
    print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
