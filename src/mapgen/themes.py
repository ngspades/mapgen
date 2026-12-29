"""Map themes: one generator, several worlds.

A theme is a bag of numbers and names the stages read: how wet and how high
the land is, which biomes win, what a town is built of and how its roofs look,
which trees grow, which kinds of places are scattered over the map and which
landmarks it has. `temperate` is the generator's original world; the others
bend it toward a region (the Middle East, the countryside, Asia, Europe) or a
place (Rio de Janeiro, with its landmarks).
"""

from . import terrain as T
from . import voxels as V


class Theme:
    name = "temperate"
    title = "World"
    fog = (150, 190, 230)
    # ---- terrain
    water_frac = 0.20        # share of the map under water
    mount_q = 0.78           # mountains where their noise is over this quantile
    mount_h = 1.0            # their height, times the default
    hills = 16.0             # rolling hills' amplitude
    base_amp = 36.0
    rim = 1.0                # the mountain rim round the map
    dunes = 0.0              # ripples on low ground (blocks)
    terraces = False         # stepped paddies on wet hillsides
    rivers = None            # count, None = by size
    custom_height = None     # name of a terrain function in terrain.py
    # ---- climate
    t_off = 0.0
    m_off = 0.0
    snow_shift = 0.0         # added to the snow line
    beach = 3.0              # beaches up to this elevation
    biome_bias = {}
    stone = None             # (rock, dark rock, deep stone), None = grey
    # ---- fields painted on open plains: share of the patches that are crops
    fields = 0.0
    crops = ()
    # ---- places
    kinds = ("village", "village", "farm")     # cycled for the sites besides the city and bases
    harbors = True
    villages = None          # (at 512, at 1024), None = (4, 10)
    city_radius = 1.0
    # ---- architecture
    city_styles = None       # None = structures.CITY_STYLES
    max_floors = 6
    house_roof = "gable"
    block_roof = "flat"      # mid-rise blocks
    tower_roof = "flat"
    sky_floors = 0           # storeys of the tallest towers on a map taller than 64 (0: none)
    street = V.ASPHALT
    walk = V.SIDEWALK
    lane_lines = True
    garages = True
    warehouses = True
    subway = True
    rock_elev = 36.0         # bare rock above this elevation
    tree_line = 42.0
    city_landmark = None     # a landmark built on a block by the plaza
    village_styles = ("wood", "tan", "plaster", "yellow", "brick")
    village_roof = "gable"
    village_hall = "hall"
    village_ground = None
    highway = V.ASPHALT
    road = V.GRAVEL
    # ---- vegetation: biome -> ((kind, weight), ...); a missing biome keeps the default
    trees = {}
    density = {}
    # ---- acceptance
    need_bridge = True
    min_caves = 2
    min_land = 0.62
    min_base_dist = 220
    landmarks = ()


class Temperate(Theme):
    sky_floors = 16


class MiddleEast(Theme):
    name = "middle_east"
    sky_floors = 16
    title = "Desert"
    fog = (222, 204, 170)
    water_frac = 0.05
    mount_q = 0.86
    mount_h = 0.75
    hills = 11.0
    rim = 0.8
    dunes = 2.6
    rivers = 1
    t_off = 0.42
    m_off = -0.34
    snow_shift = 40.0
    biome_bias = {T.DESERT: 0.55, T.FOREST: -1.2, T.TAIGA: -3.0, T.SWAMP: -3.0, T.PLAINS: -0.5}
    stone = (V.SANDSTONE, V.SANDSTONE_DARK, V.SANDSTONE_DARK)
    kinds = ("village", "village", "village", "farm")
    harbors = False
    city_styles = ("sandstone", "adobe", "whitewash", "sandstone", "adobe")
    max_floors = 4
    house_roof = "flat"
    street = V.PACKED_DIRT
    walk = V.SANDSTONE
    lane_lines = False
    garages = False
    subway = False
    city_landmark = "mosque"
    village_styles = ("adobe", "sandstone", "whitewash")
    village_roof = "flat"
    village_hall = "mosque"
    village_ground = V.PACKED_DIRT
    road = V.PACKED_DIRT
    trees = {T.DESERT: (("palm", .25), ("cactus", .25), ("dead", .2), ("bush", .3)),
             T.SAVANNA: (("palm", .5), ("olive", .3), ("bush", .2)),
             T.PLAINS: (("palm", .5), ("olive", .5)),
             T.BEACH: (("palm", 1.0),)}
    density = {T.SAVANNA: 3.0, T.DESERT: 0.6}
    need_bridge = False
    min_caves = 1
    min_land = 0.8
    warehouses = False


class Farm(Theme):
    name = "farm"
    title = "Countryside"
    fog = (165, 200, 235)
    water_frac = 0.10
    mount_q = 0.93
    mount_h = 0.55
    hills = 9.0
    base_amp = 22.0
    rim = 0.5
    t_off = 0.05
    snow_shift = 40.0
    biome_bias = {T.PLAINS: 0.45, T.DESERT: -3.0, T.TAIGA: -1.0, T.SAVANNA: -0.3}
    fields = 0.78
    crops = (V.WHEAT, V.FARM, V.FARM2, V.CORN, V.GRASS_LUSH, V.WHEAT)
    kinds = ("farm", "village", "farm", "farm")
    villages = (7, 16)
    city_radius = 0.72
    city_styles = ("brick", "tan", "wood", "yellow", "plaster")
    max_floors = 3
    block_roof = "gable"
    subway = False
    city_landmark = "church"
    village_hall = "church"
    road = V.PACKED_DIRT
    trees = {T.PLAINS: (("oak", .55), ("bush", .3), ("autumn", .15))}
    density = {T.FOREST: 0.6}
    need_bridge = False
    min_caves = 0
    min_land = 0.75


class Asia(Theme):
    name = "asia"
    sky_floors = 14
    title = "Asia"
    fog = (188, 204, 214)
    water_frac = 0.17
    mount_q = 0.77
    mount_h = 1.05
    hills = 13.0
    terraces = True
    t_off = 0.04
    m_off = 0.16
    snow_shift = 6.0
    biome_bias = {T.FOREST: 0.3, T.DESERT: -3.0, T.SAVANNA: -1.0}
    kinds = ("village", "temple", "village", "farm")
    city_styles = ("lacquer", "paper", "concrete", "paper", "blue")
    house_roof = "pagoda"
    block_roof = "pagoda"
    city_landmark = "pagoda"
    village_styles = ("paper", "lacquer", "wood")
    village_roof = "pagoda"
    village_hall = "shrine"
    trees = {T.FOREST: (("bamboo", .42), ("cherry", .07), ("oak", .24), ("pine", .17), ("bush", .1)),
             T.PLAINS: (("cherry", .25), ("bamboo", .3), ("oak", .15), ("bush", .3)),
             T.TAIGA: (("pine", .7), ("bamboo", .2), ("bush", .1)),
             T.SWAMP: (("bamboo", .5), ("reed", .5))}
    density = {T.PLAINS: 1.4}
    min_caves = 1
    need_bridge = False
    warehouses = False


class Europe(Theme):
    name = "europe"
    sky_floors = 11
    title = "Europe"
    fog = (160, 192, 226)
    water_frac = 0.16
    mount_q = 0.80
    hills = 14.0
    t_off = -0.04
    m_off = 0.06
    biome_bias = {T.DESERT: -3.0, T.SAVANNA: -0.8, T.PLAINS: 0.15}
    fields = 0.34
    crops = (V.VINE, V.WHEAT, V.VINE, V.FARM2)
    kinds = ("village", "castle", "village", "farm")
    city_styles = ("timber", "stone", "plaster", "yellow", "timber", "tan")
    max_floors = 4
    house_roof = "steep"
    block_roof = "steep"
    tower_roof = "steep"
    street = V.COBBLE
    lane_lines = False
    garages = False
    city_landmark = "church"
    village_styles = ("timber", "stone", "plaster", "timber")
    village_roof = "steep"
    village_hall = "church"
    road = V.COBBLE
    trees = {T.PLAINS: (("cypress", .35), ("oak", .35), ("olive", .15), ("bush", .15)),
             T.FOREST: (("oak", .5), ("pine", .2), ("autumn", .15), ("bush", .15))}
    min_caves = 1
    warehouses = False


class Rio(Theme):
    name = "rio"
    sky_floors = 16
    title = "Rio"
    fog = (150, 202, 236)
    custom_height = "make_height_rio"
    rivers = 0
    t_off = 0.12
    m_off = 0.30
    snow_shift = 60.0
    beach = 4.2
    biome_bias = {T.FOREST: 0.35, T.BEACH: 0.8, T.DESERT: -3.0, T.TAIGA: -3.0, T.SAVANNA: -1.5, T.SWAMP: -2.0}
    stone = (V.GRANITE, V.GRANITE_DARK, V.GRANITE_DARK)
    kinds = ("village", "village", "harbor")
    villages = (2, 6)
    city_styles = ("whitewash", "concrete", "plaster", "blue", "yellow", "whitewash")
    village_styles = ("plaster", "yellow", "whitewash", "tan")
    trees = {T.FOREST: (("jungle", .5), ("palm", .2), ("oak", .15), ("bush", .15)),
             T.PLAINS: (("palm", .5), ("jungle", .25), ("bush", .25)),
             T.BEACH: (("palm", 1.0),)}
    density = {T.BEACH: 0.5}
    need_bridge = False
    min_caves = 1
    min_land = 0.5
    min_base_dist = 180
    city_radius = 0.78
    landmarks = ("rio",)
    warehouses = False
    rock_elev = 99.0
    tree_line = 54.0


THEMES = {t.name: t for t in (Temperate, MiddleEast, Farm, Asia, Europe, Rio)}
ALIASES = {"desert": "middle_east", "oriente_medio": "middle_east", "fazenda": "farm", "countryside": "farm",
           "europa": "europe", "rio_de_janeiro": "rio", "default": "temperate", "world": "temperate"}


def get(name):
    if isinstance(name, Theme):
        return name
    name = (name or "temperate").lower().replace("-", "_")
    name = ALIASES.get(name, name)
    if name not in THEMES:
        raise KeyError("unknown theme %r (themes: %s)" % (name, ", ".join(sorted(THEMES))))
    return THEMES[name]()
