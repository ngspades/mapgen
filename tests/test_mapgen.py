#!/usr/bin/env python3
# Tests of the map generator.
#
#     python3 -m unittest discover -s tests          (about two minutes)
#     python3 tests/test_mapgen.py SiteTest          (one class)
#
# A 512 world is generated (a few seconds) and checked: the VXL is read back,
# the generator's guarantees hold (bridges, caves, bases far apart, everything
# reachable on foot), the same seed gives the same bytes, a 128 layer map has
# its towers, helipads and a colosseum that can be walked into, and the site's
# build is reproducible. Set MAPGEN_MAPLIB to the server repository's tools
# folder to also read the VXL back with its own reader.
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from mapgen import check, settle, voxels as V  # noqa: E402
from mapgen.generate import generate  # noqa: E402

SEED = 3


def find_maplib():
    p = os.environ.get("MAPGEN_MAPLIB")
    return p if p and os.path.exists(os.path.join(p, "maplib.py")) else None


def build(seed):
    """the world of the first accepted seed from `seed` (and that seed)"""
    g, kept, _ = generate(512, seed, log=lambda m: None)
    return g, kept


class WorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.seed = build(SEED)

    def test_sites(self):
        kinds = [s.kind for s in self.g.sites]
        self.assertEqual(kinds[0], "city")
        self.assertIn("base1", kinds)
        self.assertIn("base2", kinds)
        b = [s for s in self.g.sites if s.kind.startswith("base")]
        self.assertGreater(np.hypot(b[0].x - b[1].x, b[0].y - b[1].y), 200)

    def test_features(self):
        self.assertGreater(self.g.n_bridges, 0)
        self.assertGreaterEqual(len(self.g.caves), 2)
        self.assertGreater(self.g.city_info["garages"], 0)
        # water, and mountains: some column's top is the water plane, some is above z = 25
        top = self.g.world.top()
        self.assertTrue((top >= V.WATER_Z).any())
        self.assertTrue((top < 25).any())

    def test_underground_exists(self):
        # air below the surface: caves, tunnels, the subway, the car parks, the bunkers
        w = self.g.world
        top = w.top()
        zs = np.arange(V.DEPTH)[None, None, :]
        under = (w.mat == V.AIR) & (zs > top[..., None] + 2) & (zs < V.WATER_Z - 1)
        self.assertGreater(int(under.sum()), 20000)

    def test_nothing_floats(self):
        # every solid voxel is joined face to face to the bottom of the map: in the
        # game a loose piece falls at the first shot near it
        self.assertEqual(int(settle.floating(self.g.world.mat).sum()), 0)

    def test_floating_without_scipy(self):
        # the numpy fallback finds the same loose pieces as scipy
        w = V.World(24)
        w.mat[:, :, 40:] = V.DIRT
        w.mat[5:9, 5:9, 30:40] = V.BRICK          # a pillar on the ground
        w.mat[5:15, 5:9, 29] = V.CONCRETE         # a slab on it, reaching out: held
        w.mat[18, 18, 20] = V.LEAF                # a lone leaf: floats
        w.mat[12, 12, 33] = V.WOOD                # touches the slab's underside? no: floats
        solid = w.mat > 0
        a = settle._grounded_numpy(solid)
        self.assertFalse(a[18, 18, 20])
        self.assertFalse(a[12, 12, 33])
        self.assertTrue(a[14, 8, 29])
        try:
            b = settle._grounded_scipy(solid)
        except ImportError:
            return
        self.assertTrue((a == b).all())

    def test_spawns_are_sound(self):
        self.assertEqual(self.g.check_spawns(), [])

    def test_everything_reachable_on_foot(self):
        rep = check.report(self.g.world, self.g.sites)
        lost = [k for k, v in rep["foot"].items() if not k.startswith("_") and not v]
        self.assertEqual(lost, [])
        self.assertGreater(rep["foot"]["_open_fraction"], 0.6)

    def test_vxl_is_valid_and_deterministic(self):
        mp = find_maplib()
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.vxl")
            self.g.world.write_vxl(a, self.seed)
            with open(a, "rb") as f:
                data = f.read()
            if mp:
                sys.path.insert(0, mp)
                import maplib
                masks = maplib.solid_masks(data, 512, 512, 64)
                self.assertIsNotNone(masks, "the VXL does not walk to its exact end")
                # the solid cells read back are the ones in the array
                sol = self.g.world.mat > 0
                for y in (0, 100, 257, 511):
                    for x in (0, 7, 256, 511):
                        want = sum(1 << z for z in range(64) if sol[x, y, z])
                        self.assertEqual(masks[y * 512 + x], want)
            g2, seed2 = build(self.seed)
            self.assertEqual(seed2, self.seed)
            b = os.path.join(d, "b.vxl")
            g2.world.write_vxl(b, seed2)
            with open(b, "rb") as f:
                self.assertEqual(data, f.read())


class ThemeTest(unittest.TestCase):
    """every theme makes a sound map that shows what it is"""

    MARK = {"middle_east": (V.SANDSTONE, V.DESERT_SAND), "farm": (V.WHEAT, V.HAY), "asia": (V.BAMBOO, V.ROOF_JADE),
            "europe": (V.TIMBER, V.COBBLE), "rio": (V.SOAPSTONE, V.JUNGLE)}

    def test_themes(self):
        for name, marks in self.MARK.items():
            with self.subTest(theme=name):
                g, seed, rep = generate(512, 1, log=lambda m: None, theme=name)
                self.assertEqual(g.theme.name, name)
                self.assertEqual(int(settle.floating(g.world.mat).sum()), 0)
                lost = [k for k, v in rep["foot"].items() if k.startswith("base") and not v]
                self.assertEqual(lost, [])
                for m in marks:
                    self.assertTrue((g.world.mat == m).any(), "%s has no %s" % (name, V.NAMES[m]))
                if name == "rio":
                    # the statue stands on a real peak, and the road up it can be walked
                    x, y = g.marks["corcovado"]
                    self.assertGreaterEqual(g.elev[x, y], 38)
                    self.assertGreater(g.elev[x, y] - g.elev[x - 50:x + 51:10, y - 50:y + 51:10].mean(), 12)
                    self.assertTrue(rep["foot"]["summit@%d,%d" % (x, y)])

    def test_unknown_theme(self):
        from mapgen import themes
        with self.assertRaises(KeyError):
            themes.get("atlantis")
        self.assertEqual(themes.get("fazenda").name, "farm")

    def test_viewer(self):
        from mapgen import viewer
        w = V.World(32)
        w.mat[:, :, 40:] = V.GRASS
        w.mat[10:14, 10:14, 34:40] = V.BRICK
        with tempfile.TemporaryDirectory() as d:
            n, size = viewer.write(w, os.path.join(d, "v.html"), "Test", [("Tower", 12, 12, 30)])
            # the top of the ground and the tower, the tower's four sides, the map's four sides
            self.assertEqual(n, 32 * 32 + 4 * 4 * 6 + 4 * 32 * 24)
            with open(os.path.join(d, "v.html")) as f:
                page = f.read()
            self.assertIn("Tower", page)
            self.assertNotIn("__DATA__", page)


class SiteTest(unittest.TestCase):
    """the website: the same generator, handed to a page instead of a folder"""

    def test_export_is_the_command_line_map(self):
        # what the site downloads is byte for byte what the tool writes
        from mapgen import export
        r = export.make(512, SEED, "temperate", log=lambda m: None)
        g, seed = build(SEED)
        self.assertEqual(r["seed"], seed)
        self.assertEqual(r["name"], "World_512_%d" % seed)
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.vxl")
            g.world.write_vxl(a, seed)
            with open(a, "rb") as f:
                self.assertEqual(r["vxl"], f.read())
        self.assertEqual(len(r["faces"]), 8 * sum(r["meta"]["counts"]))
        self.assertIn("map_size = [512, 512, 64]", r["toml"])
        self.assertIn("team2 = { start = [", r["toml"])
        self.assertTrue(any(p["name"] == "City" for p in r["meta"]["places"]))

    def test_site_build(self):
        import zipfile
        import build_site
        with tempfile.TemporaryDirectory() as d:
            tag = build_site.build(d)
            self.assertEqual(sorted(os.listdir(d)), [".nojekyll", "404.html", "apple-touch-icon.png", "favicon.svg", "icon-32.png", "index.html", "mapgen.zip", "ngmap.js", "ngmap.wasm", "og.png", "viewer.js", "worker.js"])
            with zipfile.ZipFile(os.path.join(d, "mapgen.zip")) as z:
                names = z.namelist()
            # everything export.make imports, and nothing that needs Pillow
            for n in ("export", "generate", "world", "viewer", "themes", "landmarks", "settle", "voxels"):
                self.assertIn("mapgen/%s.py" % n, names)
            self.assertNotIn("mapgen/render.py", names)
            for n in ("index.html", "worker.js", "404.html"):
                with open(os.path.join(d, n)) as f:
                    page = f.read()
                self.assertNotIn("__BUILD__", page)
                if n != "404.html":
                    self.assertIn(tag, page)
            self.assertEqual(build_site.build(d), tag)       # the same sources, the same build

    def test_generator_needs_no_pillow(self):
        # the page loads numpy alone: nothing export.make reaches may import PIL or need scipy
        import subprocess
        code = ("import sys; sys.modules['PIL'] = None; sys.modules['scipy'] = None; sys.path.insert(0, %r);"
                "from mapgen import export; print(export.toml_text('a', export.themes.get('rio'), 1, 512,"
                "{'base1': (1, 2, 3, 4), 'base2': (5, 6, 7, 8)}).count('team'))" % SRC)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "2", r.stderr[-400:])


def decode_vxl(data, size, depth):
    """the solid cells of a VXL file, read back column by column (spans: length in
    words, top colours start, top colours end, air start; the solid of a span runs
    to the next span's air start, the last one to the bottom)"""
    out = np.zeros((size, size, depth), bool)
    p = 0
    for y in range(size):
        for x in range(size):
            spans = []
            while True:
                n, s, e, a = data[p], data[p + 1], data[p + 2], data[p + 3]
                spans.append((s, a))
                if n == 0:
                    p += 4 + 4 * (e - s + 1)
                    break
                p += 4 * n
            for i, (s, _) in enumerate(spans):
                end = spans[i + 1][1] if i + 1 < len(spans) else depth
                out[x, y, s:end] = True
    assert p == len(data), "the file does not end where its columns do"
    return out


class TallTest(unittest.TestCase):
    """a map of 128 layers: the same land with sky over it, skyscrapers and a colosseum"""

    @classmethod
    def setUpClass(cls):
        cls.g, cls.seed, _ = generate(512, SEED, log=lambda m: None, height=128)
        cls.mat = cls.g.world.mat.copy()

    @classmethod
    def tearDownClass(cls):
        V.set_height(64)

    def test_height_is_checked(self):
        for bad in (32, 100, 0, 129):
            with self.assertRaises(ValueError):
                V.set_height(bad)

    def test_shape_and_water(self):
        self.assertEqual(self.mat.shape, (512, 512, 128))
        self.assertTrue((self.mat[:, :, 127] > 0).all())              # the water layer is the last one
        top = np.argmax(self.mat > 0, axis=2)
        self.assertGreater(int((top >= 127).sum()), 1000)              # and the lakes are there

    def test_sky_holds_the_towers(self):
        # the land keeps its place counted from the bottom: no mountain is in the upper half
        # beyond the buildings, and the tallest building stands well over the ground
        hq = self.g.skyline.get("hq")
        self.assertIsNotNone(hq)
        x, y, _, floors = hq
        self.assertGreaterEqual(floors, 12)
        col = self.mat[x + 5, y + 5]
        height = int(127 - np.argmax(col > 0))
        self.assertGreater(height, 60 + 18, "the tower is %d layers up" % height)

    def test_helipad_and_the_name(self):
        x, y = self.g.skyline["hq"][:2]
        mat = self.mat
        # a yellow ring and a white H on the roof: find the highest row with ROAD_LINE over the plaza
        zs = np.nonzero((mat[x - 12:x + 13, y - 12:y + 13] == V.ROAD_LINE).any(axis=(0, 1)))[0]
        self.assertTrue(len(zs), "no helipad ring on the tower")
        z = int(zs.min())
        self.assertLess(z, 60)
        self.assertTrue((mat[x - 12:x + 13, y - 12:y + 13, z] == V.WHITE).any())
        # the letters: bright cells down a wall of the tower
        wall = mat[x - 14:x + 15, y - 14:y + 15]
        self.assertGreater(int((wall == V.LAMP).sum()), 100)

    def test_vxl_reads_back(self):
        data = self.g.world.vxl_bytes(self.seed)
        solid = decode_vxl(data, 512, 128)
        self.assertTrue((solid == (self.mat > 0)).all())

    def test_the_64_map_is_unchanged(self):
        # the sky only exists on a tall map: the classic one has none of these
        g, _, _ = generate(512, SEED, log=lambda m: None, height=64)
        try:
            self.assertEqual(g.world.mat.shape[2], 64)
            self.assertEqual(g.skyline, {})
        finally:
            V.set_height(64)


class ColosseumTest(unittest.TestCase):
    def test_colosseum_is_walkable_from_outside(self):
        from collections import deque
        g, _, _ = generate(1024, 21, 4, 14, lambda m: None, "temperate", 128)
        try:
            col = [s for s in g.sites if s.kind == "colosseum"]
            self.assertTrue(col, "no colosseum site")
            self.assertIn("colosseum", g.skyline)
            mat = g.world.mat
            cx, cy = col[0].x, col[0].y
            gz = V.WATER_Z - int(round(col[0].elev))
            solid = (mat > 0) & ~np.isin(mat, V.LEAVES + (V.LAMP,))

            def standing(x, y, z):
                return abs(x - cx) < 110 and abs(y - cy) < 100 and 4 <= z < 127 and solid[x, y, z] and not solid[x, y, z - 3:z].any()

            start = None
            for dx in range(0, 12):
                for z in range(4, 127):
                    if standing(cx + 97 + dx, cy, z):
                        start = (cx + 97 + dx, cy, z)
                        break
                if start:
                    break
            self.assertIsNotNone(start)
            seen, q, reached, high = {start}, deque([start]), False, gz
            while q:
                x, y, z = q.popleft()
                high = min(high, z)
                reached |= abs(x - cx) < 3 and abs(y - cy) < 3 and abs(z - gz) < 2
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    for nz in (z, z - 1, z + 1, z + 2, z + 3):
                        if (nx, ny, nz) not in seen and standing(nx, ny, nz):
                            if nz < z and solid[x, y, nz - 3:nz].any():
                                continue
                            seen.add((nx, ny, nz))
                            q.append((nx, ny, nz))
                            break
            self.assertTrue(reached, "the arena cannot be reached on foot from outside")
            self.assertGreaterEqual(gz - high, 20, "the stands cannot be climbed")
        finally:
            V.set_height(64)


class SizeTest(unittest.TestCase):
    """2048 maps: the counts that grow with the map, and the 3D view that has to draw them"""

    def test_counts_grow_with_the_map(self):
        from mapgen.world import by_size
        self.assertEqual([by_size(s, 3, 8, 20) for s in (512, 1024, 2048)], [3, 8, 20])
        from mapgen import SIZES
        self.assertEqual(SIZES, (512, 1024, 2048))

    def test_cli_takes_every_size(self):
        from mapgen import cli
        for size in (512, 1024, 2048):
            self.assertEqual(cli.build_parser().parse_args(["--size", str(size)]).size, size)
        with self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["--size", "4096"])

    def test_coarse_cells(self):
        from mapgen import viewer
        m = np.zeros((8, 8, 8), np.uint8)
        m[2:4, 2:4, 6:] = V.DIRT                 # a block of earth at the bottom
        m[3, 3, 5] = V.GRASS                     # a block of grass on top of it
        c = viewer.coarse_mat(m, 2)
        self.assertEqual(c.shape, (4, 4, 4))
        self.assertEqual(int(c[1, 1, 3]), V.DIRT)
        self.assertEqual(int(c[1, 1, 2]), V.GRASS)   # grass is the top-most block of its cell
        self.assertEqual(int((c > 0).sum()), 2)
        self.assertIs(viewer.coarse_mat(m, 1), m)

    def test_chunks_do_not_change_the_faces(self):
        from mapgen import viewer
        w = V.World(48)
        w.mat[:, :, 40:] = V.GRASS
        w.mat[10:30, 10:30, 30:40] = V.BRICK
        w.mat[20:24, 5:44, 33:40] = V.CONCRETE
        one = viewer.faces(w, 3)
        old = viewer.CHUNK
        try:
            viewer.CHUNK = 7                        # a chunk edge cuts through the buildings
            many = viewer.faces(w, 3)
        finally:
            viewer.CHUNK = old
        for a, b in zip(one, many):
            self.assertTrue((a == b).all())

    def test_lod_draws_fewer_faces_in_cells(self):
        from mapgen import viewer
        g, _ = build(SEED)
        full = sum(len(p) for p in viewer.faces(g.world, 1, 1))
        half = viewer.faces(g.world, 1, 2)
        self.assertLess(sum(len(p) for p in half), full / 4)
        for p in half:
            self.assertLess(int(p["x"].max()), 256)         # places in cells of 2
        meta, raw = viewer.pack(g.world, "t", (), 1, lod=2)
        self.assertEqual(meta["scale"], 2)
        self.assertEqual(len(raw), 8 * sum(meta["counts"]))
        self.assertEqual(viewer.pack(g.world, "t")[0]["scale"], 1)      # a 512 map is drawn block by block
        self.assertEqual(viewer.auto_lod(2048), 2)

    @unittest.skipUnless(os.environ.get("MAPGEN_SLOW"), "a whole 2048 map: about 80 s and 3 GB (set MAPGEN_SLOW=1)")
    def test_a_2048_map(self):
        g, seed, rep = generate(2048, 1, log=lambda m: None)
        self.assertEqual(g.world.mat.shape, (2048, 2048, 64))
        self.assertGreater(len(g.rivers), 5)
        self.assertGreaterEqual(len(g.caves), 8)
        self.assertGreaterEqual(sum(1 for s in g.sites if s.kind in ("village", "farm", "harbor")), 12)
        self.assertEqual(int(settle.floating(g.world.mat).sum()), 0)
        lost = [k for k, v in rep["foot"].items() if not k.startswith("_") and not v]
        self.assertEqual(lost, [])


if __name__ == "__main__":
    unittest.main()
