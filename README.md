<p align="center"><img src="docs/banner.png" alt="NEXGEN SPADES mapgen" width="100%"></p>

# mapgen

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A procedural **Ace of Spades world generator**: a whole map from a seed, with the land,
rivers and lakes, a city with skyscrapers, villages, two team bases, roads with bridges
and tunnels, and caves, every part joined to the others and reachable on foot.
It makes `512`, `1024` and `2048` blocks a side, `64` or `128` layers deep.

**Try it in your browser: <https://ngspades.github.io/mapgen/>** (pick a setting, a size and
a seed; turn the map in 3D; download the `.ngmap`, or the `.vxl` and `.toml`).

![A 512 x 512 x 128 temperate map: the NGSPADES tower and the city, lakes, villages and snow](docs/img/temperate-512-h128.png)

## What it makes

- **Six settings**: temperate, Middle East, countryside, Asia, Europe and Rio de Janeiro (with Christ the Redeemer).
- **Tall maps** (`--height 128`): the same land with 64 more layers of sky, for skyscrapers
  with helipads, the **NGSPADES** tower and a giant walkable **colosseum**.
- **Huge maps** (`--size 2048`): 16 times the area of a 512 map, with the rivers, caves and
  villages growing with it, and a 3D view that draws it in blocks of 2 x 2 x 2.
- **Always playable**: a seed is only kept when the bases are far apart, the spawns are dry and
  level, both bases reach every settlement on foot, and nothing floats.
- **The same map everywhere**: the website runs this very package in your browser
  ([Pyodide](https://pyodide.org)), so a seed gives the same bytes on the page and on the
  command line.

## Install and run

```bash
pip install "mapgen @ git+https://github.com/ngspades/mapgen"      # numpy only
pip install "mapgen[images,fast] @ git+https://github.com/ngspades/mapgen"   # + Pillow pictures, scipy

mapgen --seed 7                                  # 512 x 512 x 64, temperate
mapgen --seed 7 --size 1024 --height 128 --theme rio
mapgen --seed 7 --size 2048                      # about 75 s and 3 GB
mapgen --help
```

Every run writes a folder in `./generated-maps/`:

| File | What |
| --- | --- |
| `<Name>.vxl` | the map |
| `<Name>.toml` | its size, game modes, fog and the two spawn rectangles |
| `viewer.html` | the map in 3D: open it in a browser, no server needed |
| `preview.png`, `iso.png` | a top view and an isometric view (with Pillow) |

| Option | |
| --- | --- |
| `--size {512,1024,2048}` | the map's side in blocks |
| `--height {64,128}` | layers; 128 is sky for tall buildings |
| `--theme` | `temperate`, `middle_east`, `farm`, `asia`, `europe`, `rio` |
| `--seed N`, `--tries N` | the first seed to try, and how many to try |
| `--villages N` | settlements besides the city and the bases |
| `--lod {1,2,4}` | the 3D view's detail (2 by default at 2048) |
| `--maplib DIR`, `--ngmap` | check the VXL with the server repository's tools, and write the `.ngmap` |

## Will the game open it?

`512` and `1024` at `64` layers are the sizes the game plays. `2048` and `128` layers are valid files
that the game **cannot open yet**: its server, client and bots are fixed at those sizes. The generator is
ahead of the game on purpose, so maps for the next format exist when it lands.
See [docs/generator.md](docs/generator.md#known-limits).

## Develop

```bash
python3 -m unittest discover -s tests            # about two minutes
MAPGEN_SLOW=1 python3 tests/test_mapgen.py SizeTest   # also a whole 2048 map (80 s, 3 GB)
python3 scripts/build_site.py --out /tmp/mapgen-site --serve 8765
```

The documentation is in [docs/generator.md](docs/generator.md): themes, tall maps, sizes, the 3D viewer,
the website, the checks, and how the generator is built.

## License

[MIT](LICENSE)
