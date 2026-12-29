# Changelog

## 1.0.0

- The generator, moved out of the game's repository into its own: six settings, 512 and 1024 maps.
- `--height 128`: skyscrapers with helipads, the NGSPADES tower, a giant walkable colosseum.
- `--size 2048`: counts that grow with the map (rivers, caves, villages), river lengths in blocks
  rather than map fractions, and a 3D view built in slabs with a level of detail (`--lod`).
- A `mapgen` command, a package under `src/`, and an optional `--maplib` check against the server's reader.
- The website: Pyodide runs the package in the browser; sizes 512 and 1024 in the page, 2048 as a command
  to run locally; shareable links; English and Portuguese.
