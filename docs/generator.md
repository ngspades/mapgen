# The generator (`mapgen`)

A procedural map generator for 512, 1024 and 2048 blocks a side, 64 or 128 layers
deep. It needs numpy only (Pillow for the two pictures, scipy to settle faster)
and writes the files a server reads: `<Name>.vxl`, `<Name>.toml` (size, modes,
the two spawn rectangles) and, with the server repository's tools, an `.ngmap`.
It makes a whole world in which every part is joined to the others: land,
rivers, a city, villages, two bases, roads, caves.

```bash
python3 -m pip install .                     # or: pip install "mapgen @ git+https://github.com/ngspades/mapgen"
mapgen --seed 7 --size 512 --out /tmp/maps
mapgen --seed 7 --size 1024 --height 128 --theme rio
mapgen --seed 7 --size 2048 --maplib ../ngspades-server/tools --ngmap
```

`--out` defaults to `./generated-maps`. A map folder also gets `preview.png` (top
view) and `iso.png` (isometric), when Pillow is installed, and `viewer.html`. Same
seed, size and height, same map (a rejected seed moves on to the next one: the
folder is named after the seed that was kept, `World_512_10`, whatever you
asked for).

## Sizes (`--size`)

| Size | Area | Command line | Memory | 3D view |
| --- | --- | --- | --- | --- |
| 512 | 1x | 3 s | 0.3 GB | every block, about 1.5 million faces |
| 1024 | 4x | 15 s | 1 GB | every block, about 6 million faces |
| 2048 | 16x | 75 s | 3 GB (5 GB at height 128) | blocks of 2 x 2 x 2, about 3 million faces |

Measured on an Apple M4. The terrain is drawn at the same scale on every size
(a 2048 map is not a 512 map stretched: it has more mountains, lakes and plains),
and what a map holds grows with it (`world.by_size`):

| | 512 | 1024 | 2048 |
| --- | --- | --- | --- |
| rivers | 3 | 7 | 16 |
| cave passages | 3 | 8 | 20 |
| villages, farms, harbours | 4 | 10 | 24 |

The city, the two bases and the colosseum are one each; the distance between the
two bases grows with the square root of the side. A 2048 map is 16 times the
voxels, so it is the biggest thing the tool makes: a few minutes of patience and
a computer with 8 GB, not a phone, and not a browser tab (WebAssembly memory ends
at 4 GB): the website hands you the command instead.

**The 3D view of a 2048 map** draws cells of 2 x 2 x 2 blocks (`--lod 2`, the
default for that size; `--lod 1` draws every block and makes a file many times bigger, `--lod 4` is a
sketch). A cell is solid when any of its blocks is, and has the
material of its top-most one (`viewer.coarse_mat`); the viewer's shader scales the
cells back up (`meta.scale`). The faces are built a slab of 64 columns at a time,
so no temporary is bigger than a slab, whatever the size.

## Themes (`--theme`, `src/mapgen/themes.py`)

One generator, several worlds. A theme is a class of numbers and names every
stage reads: how wet and how high the land is, which biomes win, what a town is
built of and how its roofs look, which trees grow, which places are scattered
over the map and which landmarks it has. The map's folder is named after it
(`Rio_512_7`), and its fog colour goes into the toml.

| Theme | What it looks like |
| --- | --- |
| `temperate` (default) | the original world: mountains with snow, lakes, forest, taiga, a brick and concrete city |
| `middle_east` | desert over most of the map with dune ripples and sandstone cliffs, an oasis or a wadi instead of lakes, palms and olive trees by the water; towns of sandstone, mud brick and whitewash with flat roofs and battlements, packed-earth streets, a mosque (dome, minarets) by the plaza and a small one in every village |
| `farm` | gentle country: low hills, almost no mountains, a patchwork of crop fields over the plains (wheat, ploughed rows, corn, pasture; `Gen._fields`), many farms with barns, silos, windmills and hay, villages round a church, a small town, dirt roads |
| `asia` | wet hills with rice terraces cut into steps (`terrain.terrace`), bamboo groves and cherry trees; roofs are hipped with wide upturned eaves, an eave at every storey (`roof="pagoda"`), a five-tier pagoda in the city, temples (pagoda, prayer hall, torii gates, stone lanterns), a shrine and a torii in every village |
| `europe` | an old town: cobbled streets, half-timbered houses over stone ground floors under steep tiled roofs, a church with a spire by the square, vineyards and wheat on the plains, cypresses, a castle (curtain wall, corner towers, keep) |
| `rio` | Rio de Janeiro: the sea to the south with two crescent bays and wide beaches, a promenade in black and white waves with an avenue behind it and parasols on the sand, the city on the coastal plain, the forested massif behind, **Corcovado** with **Christ the Redeemer** on its summit and a road spiralling up to it, the **Sugarloaf** on a spit with its cable car, and a favela on a hillside |

The `rio` terrain is its own function (`terrain.make_height_rio`); the others
bend the generic one. Aliases: `desert`, `fazenda`, `europa`, `rio_de_janeiro`.
A theme also sets what a seed must have to be kept (a desert map needs no
bridge, the countryside no cave).

Adding a theme is a class in `themes.py`. What it can use that is already
there: roofs `flat`, `dome`, `gable`, `steep`, `pagoda`, `spire`
(`structures.building(roof=...)`); wall styles in `structures.STYLES`
(`sandstone`, `adobe`, `whitewash`, `timber`, `stone`, `lacquer`, `paper`...);
trees `oak`, `pine`, `autumn`, `palm`, `cactus`, `bamboo`, `cherry`, `cypress`,
`jungle`, `olive`; landmarks in `landmarks.py` (`mosque`, `church`, `castle`,
`windmill`, `pagoda`, `temple`, `torii`, and Rio's).

## Tall maps (`--height 128`, `src/mapgen/skyline.py`)

`--height 128` makes the same land with 64 more layers of **sky** over it. The
ground, the water and the caves keep their place counted from the bottom
(`voxels.set_height` moves `WATER_Z` to the last layer, every `63 - e` became
`WATER_Z - e`), so a seed gives the same terrain and the buildings have room
to rise. The classic `--height 64` (the default) is untouched: no tower, no
colosseum, the same bytes as before. A tall map's name ends in `_h128` and its
toml says `map_size = [n, n, 128]`.

- **Skyscrapers** (the themes with `sky_floors`: temperate, middle east, Rio 16
  storeys, Asia 14, Europe 11, not the farm): the city's blocks turn into
  towers, taller towards the middle (up to 80 layers over the ground), each with
  windows, a stair through every storey and a flat roof. The ones from 13 storeys
  up have a **helipad** on the roof (a dark disc, a yellow ring, a white H, four
  lights), clear of the stair hatch.
- **The NGSPADES tower**: the tallest, in the middle of the plaza (26 x 26, 17
  storeys). The game's name runs down all four sides, in lit letters on a dark
  panel (a 5 x 7 face, one letter under the other, read left to right from
  outside), and the roof has a larger helipad. Its button on the viewer is
  "NGSPADES Tower".
- **The colosseum**: a `colosseum` site picked with the villages (level, dry
  ground of its own, roads go to it; `roads.COLOSSEUM_RADIUS`). An ellipse of
  160 x 132 and 50 layers tall: sloped stands round a sand arena, an outer wall
  of three tiers of arches over a ring gallery, an attic with windows, eight
  tunnels in from the outside, one side ruined to a ragged edge (where it falls
  first), and the game's name chalked on the arena floor. It is walkable: the
  seats climb one block for every block across, and `test_mapgen.py` walks
  from outside, through an arch, to the arena and up the stands.
- The VXL writer takes its depth from the array (columns of up to 128 cells are
  two 64 bit words), and `test_mapgen.py` reads a 128 deep file back and checks
  it cell by cell.

What the **game** needs before it can open one is not here: the server's
`map_size` handling, the client's 64 deep chunks, the bots' planner and its one
word a column, the water plane and the `63 - z` of the wire are all fixed at 64
today.

## The 3D viewer (`viewer.html`)

Every map folder gets `viewer.html` (`mapgen/viewer.py`, `--no-viewer` to
skip it): the map in 3D in a browser, with no server, library or network.
Drag to turn it, the wheel or a pinch to zoom, the right button (or Shift, or
two fingers) to move over it, WASD or the arrows too, and a button for each
place (the city, the bases, the villages, a theme's landmarks) that jumps
there. It holds every voxel face that is open to the air, 8 bytes each,
gzipped (a 512 map: about 1.5 million faces, 4 to 9 MB; a 1024 map up to 45 MB),
drawn with WebGL 2 as instanced quads, six draw calls.

```bash
open generated-maps/Rio_512_7/viewer.html
```

## The website (`scripts/build_site.py`)

The generator as a page: someone picks a setting (the themes), a size and a
seed, presses Generate map, and turns and zooms the map in 3D a few seconds
later, with the `.vxl` and the `.toml` to download. English or Portuguese by
the browser's language (`?lang=en|pt`); the address holds the map
(`?theme=rio&size=512&seed=7` makes that map on arrival), so a link shares one.

```bash
python3 scripts/build_site.py --out /tmp/mapgen-site --serve 8765
# then open http://127.0.0.1:8765
```

Nothing is ported. The output is a static folder (about 600 KB: `index.html`,
`worker.js`, `viewer.js`, `mapgen.zip`, a favicon, the preview image) for any web host; `mapgen.zip` is
`src/mapgen/*.py` itself, run in a Web Worker by Pyodide (Python and numpy
as WebAssembly, fetched by the page from Pyodide's CDN, about 10 MB the first
visit, cached after). So the command line tool and the site give the same map
for the same seed (`SiteTest` compares the bytes), and a change to the
generator reaches both. `src/mapgen/export.py` (`make`) is the one call the
worker makes: the faces for the viewer, the VXL and the toml, no disk. The 3D
drawing is `src/mapgen/viewer.js`, the engine `viewer.html` carries too.

What the page may not use: Pillow (only `render.py` imports it, and it is left
out of the zip) and scipy (the settle pass has its numpy path). A page opened
from the disk (`file://`) cannot start a worker: serve the folder. The `.ngmap` button
runs the game's own codec (`site/assets/ngmap.js` + `ngmap.wasm`, the server repository's
`common/ngmap` compiled by `scripts/build_ngmap_wasm.sh <server clone>`; both files are
committed, so building the site needs no Emscripten) in the same worker, at quality 100
like `--ngmap`.

Measured in the app's browser on an Apple M4: a 512 map in 8.5 to 8.7 s
with 258 MB of WebAssembly memory (3 s at the command line); a 1024 Rio map in
89 and 112 s on a page just opened and 40 s in a second worker of the same
page (15 s at the command line; why the first is slower was not found), 887 MB,
6.9 million faces drawn. Planting the trees and the settle pass are most of
it. Not tried on a phone.

## What it makes

| Part | How |
| --- | --- |
| **Terrain** | domain-warped value noise, with the mountain zones cut at the noise's own 78th percentile (every seed has mountains over a fifth of the map) and the sea at a quantile too (14-16% water). Thermal erosion (`terrain.thermal_erosion`) slides material off every slope steeper than 2.2 blocks a block, so there are no straight cliffs, and peaks are compressed with a `tanh` rather than clipped (a clip leaves flat-topped plateaus). The map edge is a rim of mountains with gaps in it. |
| **Water** | the game's water is the plane at z = 63, so water is any column whose top is 63. Lakes are basins below it. Rivers start in foothill springs and follow a cheapest path (Dijkstra on a 4-block grid, with noise on the cost so they meander) to the sea or a lake; the valley around a river is graded (a bank climbs ~0.6 blocks per block), so a river is never at the foot of a wall. |
| **Biomes** | snow, rock, beach, desert, savanna, plains, forest, swamp and taiga, chosen by temperature (falls with height), moisture (rises near water) and slope. Each biome's score has its own noise added, so two biomes interleave in a ragged strip instead of meeting on a line. Rock is never one colour (dark stone, scree, bare earth patches). |
| **Settlements** | `roads.pick_sites` scores flat, dry, mid-height ground: a **city** (central, a river nearby is a plus), **two team bases** at least 250 blocks apart, and **villages, farms and a harbour** spread over the rest (4, 10 and 24, see "Sizes"). The ground under each is levelled, then falls back to the terrain over a ragged ring whose noise only ever pushes it outwards, so the level ground is never smaller than the site. |
| **City** (`layout.build_city`) | a straight street grid (streets 8 blocks wide, avenues 11, with 2 block pavements; blocks 36 apart), square blocks and **axis-aligned buildings** (the game is made of blocks, so walls are straight; `layout._warp(amp=...)` can still bend the street lattice). Windows are open holes, every storey has its own floor slab and a **stair inside** (flights alternate direction, the slab above the lower steps is opened). The town's outline is made of whole blocks, not a circle: a block is in when it is near enough for its lobe of a slow noise, so the town reaches out along some streets and stops short on others, the country comes in between its arms, and the outer blocks are houses with yards. A square plaza with a fountain in the middle; avenues every third street; downtown towers (up to 6 storeys, shopfronts), mid-rise blocks, houses with pitched roofs and yards on the outskirts, warehouses, parks, **garages** (shutter wall, pillars, a ramp down to an **underground car park**), and a **subway** under the avenues, reached by stairs in the street and by the garages' corridors. A **ruined quarter** (a decay field): abandoned buildings with holes, no roof, moss and rubble, cracked streets, dead trees. The rest are ready (see **Buildings**). The whole town is levelled to one height before anything is built (no street cell hangs over a slope or sits in a pit), and every road that arrives is carried on as a straight **entry street** to the nearest grid street, the lots it crosses left as green. |
| **Buildings** (`structures.building`) | a plinth, a trim band at every floor, corner pilasters, open windows with a lintel and a sill (each building picks its own window width, height and spacing), shutters on houses, a framed door under a canopy; a shop has a shopfront, a striped awning and a sign; flats have balconies with rails and a door onto them; a flat roof has a cornice, a parapet, the stair coming up through a railed hatch, air conditioners, often a water tank on legs and an antenna; a pitched roof has its ridge along the long side and a chimney on it. A storey is 5 levels (4 of air and the slab, `structures.STOREY`), windows are 2 or 3 blocks tall and 2 or 3 wide, flats and offices are about 20 x 18, houses 10 x 9 or 15 x 10. Inside, every storey has a wooden or tiled floor, a 5 step stair to the next one and a few pieces of furniture. Garages have half-rolled shutters and painted bays in the car park. |
| **Villages, farms, harbour** | houses in a ring around a well (some abandoned), crop fields in stripes that follow the farm's angle, a pier on posts with warehouses. |
| **Bases** | a straight walled square (a gate in the middle of each side, collapsed stretches, a watchtower at each corner, 7 blocks clear of the barracks), barracks, a command hall over an **underground bunker** with stairs, and a **tunnel out** that winds away from the enemy base until it meets daylight. The spawn rectangle is the courtyard strip beside the hall. |
| **Roads** | a network joining the city to every site, plus each site to its two nearest neighbours. A road's profile is smoothed along its length with a slope limit and pinned to the level of any town or base it crosses (so it meets their streets at their height); the terrain is graded to it, except the levelled ground of the sites. Over water or a deep gap it becomes a **bridge** (deck, rails, pillars down to the bed); under a ridge, a **tunnel** (arched, tiled lining, lamps). |
| **Caves** | winding passages through the mountains between two entrances on different slopes, radius breathing from 2 to 7 with the odd chamber; no square corridors. |
| **Vegetation** | by biome, in clumps and clearings, never in a town, a village or a base, and with every trunk at least 8 blocks from a road (a crown reaches that far), so no tree stands in or hangs over a street; inside a town trees grow only in its parks and greens, small ones set back from the pavements. Trees have trunks, forking branches and loose clumps of leaves with holes in them (`structures.leaves`), pines have tiers of drooping spokes: no solid crowns. Also palms, cacti, dead trees, reeds, bushes, boulders. |

## Checks (a seed that fails any is dropped for the next)

- the city has good ground, there is a base pair at least 220 blocks apart and
  at least 62% of the map is land (`generate.gates`);
- at least one bridge and two cave passages;
- both spawn rectangles are dry, level and inside the walled compound
  (`Gen.check_spawns`);
- every base and every settlement can be reached **on foot** from the first base
  with steps of one block, drops of up to three and no swimming
  (`mapgen/check.py`; 80-83% of the map is open ground);
- with `--maplib` (or `$MAPGEN_MAPLIB`) the VXL is read back with the server
  repository's `tools/maplib.py` (`solid_masks`), which only accepts a stream
  that walks to its exact end; a file it refuses is never left in a maps folder.

## How it is built

`src/mapgen/`: `noise.py` (hash noise, fbm, blur), `terrain.py` (height,
erosion, rivers, biomes, a Dijkstra and curve helpers), `roads.py` (sites,
roads and their profiles), `voxels.py` (materials, the `World` array, **the VXL
writer**), `structures.py` (an axis-aligned `building`, `garage`, towers,
trees), `layout.py` (city, village, farm, harbour, base), `infra.py` (bridges,
tunnels, caves), `nature.py`, `check.py`, `render.py`, `themes.py`, `landmarks.py`, `skyline.py`, `settle.py`, `viewer.py` (and `viewer.js`), `export.py` and the website's page in `site/`.

The world is a `uint8` material array `mat[x, y, z]` (z grows downwards, 0 is
air). Stages run in the order terrain -> biomes -> sites -> roads -> voxels ->
caves -> bridges and tunnels -> settlements -> vegetation -> settling, so each
stage only sees what the earlier ones made.

**Nothing floats.** In the game a piece of the world no longer joined to the
ground falls the moment a block near it is destroyed. So everything is built
joined face to face: stair steps are solid down to their floor, the garage ramp
is solid down to the car park, branches are traced face to face (`structures.path6`)
and a clump of leaves keeps only the leaves joined to its branch. The last stage
(`settle.py`) labels every solid voxel by connectivity and removes what is not
joined to the bottom of the map (on a 1024 map about two thousand voxels, all
of them pieces of the ruined buildings and the odd cell left by a cave; a piece
of a building leaves rubble under it, as a collapse would). It uses scipy when
it is installed and plain numpy otherwise. The tests check that a generated
world has no floating voxel.

The VXL writer finds every cell with an air neighbour and colours it from its
material (a per-voxel jitter and a slow tint so no surface is flat). A column
with one solid run to the bottom (nearly all of them) takes a fast path; the
rest go through a general encoder that splits a solid run into several spans
when it has exposed cells in the middle (a cave wall in thick rock), which the
format allows (the next span starts where the previous one's solid ends).

## Tuning and extending

- Biome scores: `terrain.classify`. Terrain shape: `terrain.make_height`.
- A new kind of building is a function in `structures.py` that levels its lot
  (`level_ground`), builds with `ctx.w.box/ball/put`, and sets
  `ctx.claim` to 3 so no tree grows on it.
- `src/mapgen/render.py` has `iso_view(world, box=(x0, y0, x1, y1), zoom=6)`,
  `section(world, 'y', index, a0, a1)` (a cut through the world) and
  `elevation(world, x0, x1, y0, y1)` (a facade seen straight on, a window
  darker than the wall around it), which is how the buildings, the garages,
  the subway and the tunnels were checked.

## Known limits

- Rivers end at the sea or a lake and start at foothill springs: a river
  cannot flow at a height above the plane at z = 63, so there are no
  waterfalls or mountain streams.
- Cars are not made (the garages are empty), and buildings have no furniture.
- `--size 2048` and `--height 128` make valid files that **the game cannot open yet**:
  the server's `map_size` handling, the client's 64 deep chunks and its hard coded
  63 and 64, the bots' planner (one 64 bit word a column) and the water plane are
  fixed at 512 or 1024 and 64 layers today. The generator is ahead of the game on
  purpose: it makes what the next map format will need.
- Only 64 and 128 are accepted (`--height`). The colosseum needs about 190 x 160
  blocks of level dry ground: a map without it says so and goes on.
- The colosseum is not in the "on foot" report (its stands are a wall of blocks a
  column map cannot climb); `tests/test_mapgen.py` walks into it in 3D.
- One city a map, at every size.

## Releasing the site

The site is the `gh-pages` branch, built by `scripts/build_site.py` (a static
folder, nothing else). To publish a new build:

```bash
python3 scripts/build_site.py --out /tmp/mapgen-site
git worktree add /tmp/mapgen-pages gh-pages
rsync -a --delete --exclude .git /tmp/mapgen-site/ /tmp/mapgen-pages/
git -C /tmp/mapgen-pages add -A && git -C /tmp/mapgen-pages commit -m "Site build $(git rev-parse --short HEAD)" && git -C /tmp/mapgen-pages push
```

The build's tag (a hash of the generator and the pages) is in every URL of the
page, so a visitor never gets an old worker with a new generator.
