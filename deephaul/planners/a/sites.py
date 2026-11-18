"""Planner A's private spatial index over the checkpoint's remaining deposits."""
from dataclasses import dataclass

import numpy as np

from deephaul.core.constants import DIRECTION_OFFSETS
from deephaul.core.state import World
from deephaul.core.types import RulesProfile

Cell = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Site:
    vein_id: int
    scatter_bin: Cell | None
    ore_cells: tuple[Cell, ...]


@dataclass(frozen=True, slots=True)
class SiteIndex:
    sites: tuple[Site, ...]
    portals: tuple[Cell, ...]
    charge_positions: tuple[tuple[Cell, str], ...]

    def entries(self, x, y, ore, prices, rotation):
        # Give every site its own best entry before spending spare slots on the
        # next ore cell of a represented site. Every cell can rotate into view.
        def priority(cell):
            cx, cy = cell
            return (-prices[int(ore[cy, cx]) - 1] * 1024 // (1 + abs(cx-x) + abs(cy-y)), cy, cx)
        groups = [sorted(s.ore_cells, key=priority) for s in self.sites]
        heads = sorted((g[0] for g in groups), key=priority)
        rest = sorted((cell for group in groups for cell in group[1:]), key=priority)
        pool = heads + rest
        return tuple(pool[:16] + ([pool[16 + rotation % (len(pool) - 16)]] if len(pool) > 16 else []))


def decompose(world: World, prof: RulesProfile, *, terrain=None, ore=None, entries_only=False) -> SiteIndex:
    terrain = world.terrain0 if terrain is None else terrain
    ore = world.ore0 if ore is None else ore
    ids = world.vein_id0
    groups = {}
    portals = set()
    for y, x in zip(*np.nonzero(ore)):
        x, y = int(x), int(y)
        vein = int(ids[y, x])
        key = (vein, None if vein else (x // 8, y // 8))
        groups.setdefault(key, []).append((x, y))
        portals.add((x, y))
    sites = tuple(Site(*key, tuple(cells)) for key, cells in groups.items())
    if entries_only:
        return SiteIndex(sites, (), ())
    for y, x in zip(*np.nonzero(ids)):
        x, y = int(x), int(y)
        if any(not (0 <= x+dx < prof.width and 0 <= y+dy < prof.height)
               or ids[y+dy, x+dx] != ids[y, x] for dx, dy in DIRECTION_OFFSETS.values()):
            portals.add((x, y))
    portals.update((x, 0) for x in range(prof.base_x[0], prof.base_x[1] + 1))
    for rows in prof.keel_rows:
        portals.update((int(x), y) for y in rows for x in np.flatnonzero(terrain[y] != 9))
    charges = []
    if prof.item_max[2]:
        # A blast can save a dig, clear a hazard or remove a blocking chunk.
        solid = (terrain >= 2) & (terrain <= 9)
        near = np.pad(solid[1:prof.depot_row], 1)
        centres = np.zeros_like(solid)
        for dy in range(3):
            for dx in range(3):
                centres[1:prof.depot_row] |= near[dy:dy+prof.depot_row-1, dx:dx+prof.width]
        for y, x in zip(*np.nonzero(centres)):
            for direction, (dx, dy) in DIRECTION_OFFSETS.items():
                at = int(x)-dx, int(y)-dy
                if 0 <= at[0] < prof.width and 0 <= at[1] < prof.depot_row and terrain[at[1], at[0]] != 9:
                    portals.add(at)
                    charges.append((at, direction))
    return SiteIndex(sites,
                     tuple(sorted(portals, key=lambda p: (p[1], p[0]))),
                     tuple(sorted(charges, key=lambda pair: (pair[0][1], pair[0][0], pair[1]))))
