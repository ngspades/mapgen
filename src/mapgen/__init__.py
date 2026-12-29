"""mapgen: a procedural Ace of Spades world generator.

Makes a whole map (land, rivers, cities with skyscrapers, villages, bases, roads,
caves) as a VXL with its TOML, and a 3D viewer page for it. The same package runs
unchanged in the browser (Pyodide), which is how the website works.
"""
__version__ = "1.1.0"

SIZES = (512, 1024, 2048)       # the map's side in blocks
HEIGHTS = (64, 128)             # the map's layers
