"""A generated world as the files a server reads, with no disk in between: the
command line tool writes them into a map folder, the site hands them to the
browser as downloads."""

from . import themes, viewer
from .generate import generate


def map_name(theme, size, seed, height=64):
    return "%s_%d_%d" % (theme.title, size, seed) + ("" if height == 64 else "_h%d" % height)


def toml_text(name, theme, seed, size, spawns, height=64):
    """the map's .toml: its size, modes, fog and the two spawn rectangles"""
    out = ['[map]', 'name = "%s"' % name, 'modes = ["ngctf", "ctf", "koth"]',
           'author = "ngspades world generator, theme %s, seed %d"' % (theme.name, seed),
           "fog_color = [%d, %d, %d]" % tuple(theme.fog), "map_size = [%d, %d, %d]" % (size, size, height),
           "capture_limit = 10", "", "[spawnpoints]"]
    for team, key in ((1, "base1"), (2, "base2")):
        a = spawns[key]
        out.append("team%d = { start = [%d, %d, 0], end = [%d, %d, 0] }" % (team, a[0], a[1], a[2], a[3]))
    return "\n".join(out) + "\n"


def make(size=512, seed=1, theme="temperate", log=print, tries=16, height=64):
    """one call from a seed to everything a page shows and offers: a dict of
    name, seed (the one kept), meta and faces (viewer.pack), vxl and toml"""
    th = themes.get(theme)
    g, seed, rep = generate(size, seed, tries, None, log, th, height)
    name = map_name(th, size, seed, height)
    g.step("packing the 3D view")
    meta, faces = viewer.pack(g.world, name, viewer.places_of(g), seed, th.fog)
    meta["theme"] = th.name
    meta["seed"] = seed
    meta["open"] = round(float(rep["foot"]["_open_fraction"]), 3)
    g.step("writing the map file")
    vxl = g.world.vxl_bytes(seed)
    return dict(name=name, seed=seed, meta=meta, faces=faces, vxl=vxl, toml=toml_text(name, th, seed, size, g.spawns(), height))
