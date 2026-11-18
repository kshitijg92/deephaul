"""Local ore-subset and resource-scheduled columns. All endpoints need engine replay."""
from collections import deque

import numpy as np

from deephaul.core.constants import CELL_FU, KIT_HP, ORE_MASS, cargo_mass
from . import construct, trip_kernel as k


def _finish(w, alt):
    if not w.at_base() and w.rig.items[3]:
        recalled = w.fork()
        if recalled.transaction({"type": "use", "item": "recall"}):
            yield recalled
    for goal in ("depot", "base"):
        back = w.fork()
        if construct.go(back, goal, alt) and back.actions:
            yield back


def subsets(start, entries, alt):
    """Enumerate orders of partial loads in an eight-cell or smaller ore window."""
    for x, y in entries:
        y0, x0 = max(0, y-3), max(0, x-3)
        window = start.ore[y0:y+5, x0:x+5]
        rows, cols = np.nonzero(window)
        if not 0 < len(cols) <= 8:
            continue
        cells = tuple((int(cx)+x0, int(cy)+y0) for cy, cx in zip(rows, cols))
        queue = deque([(start, (x, y))])
        while queue:
            parent, cell = queue.popleft()
            w = parent.fork()
            if not construct.go(w, cell, alt):
                continue
            yield from _finish(w, alt)
            room = w.cap(2) - cargo_mass(w.rig.cargo)
            for pos in cells:
                ore = w.ore[pos[1], pos[0]]
                if ore and ORE_MASS[ore-1] <= room:
                    queue.append((w, pos))


def infrastructure(start, entries, alt):
    """Excavate near a selected portal or connect sites before the next return."""
    for first in entries:
        w = start.fork()
        if not construct.go(w, first, alt):
            continue
        for _ in range(6):
            yield from _finish(w, alt)
            choices = construct.entries(w, alt, 4)
            if not choices:
                break
            target = choices[(alt // 8) % len(choices)]
            if not construct.go(w, target, alt):
                break


def _uses(w, direction):
    r = w.rig
    x, y = w.target(direction)
    if r.items[0] and r.fuel < w.cap(0):
        yield {"type": "use", "item": "fuel_cell"}
    if r.items[1] and r.hull < w.cap(1):
        yield {"type": "use", "item": "repair_kit"}
    if r.items[2] and w.terrain[y, x] not in (1, 10, 11):
        for d in k._OFFSETS:
            cx, cy = w.target(d)
            if abs(cx-x) <= 1 and abs(cy-y) <= 1:
                yield {"type": "use", "item": "charge", "dir": d}


def scheduled(start, goals, alt, width):
    """Set resource labels on each prefix of a fixed route, including open batches."""
    for goal in goals:
        seq = construct.route(start, goal, alt)
        if not seq:
            continue
        labels = [start]
        for index, direction in enumerate(seq):
            following = []
            # Positive item costs and finite inventory bound same-position uses.
            ready = deque(labels)
            while ready:
                w = ready.popleft()
                for action in _uses(w, direction):
                    equipped = w.fork()
                    if equipped.transaction(action):
                        ready.append(equipped)
                moved = w.fork()
                intended = moved.target(direction)
                if moved.move(direction) is not None:
                    continue
                if moved.outcome == "arrived":
                    yield moved
                elif moved.outcome == "running":
                    if (moved.rig.x, moved.rig.y) != intended:
                        if construct.go(moved, goal, alt):
                            if goal in ("depot", "base"):
                                yield moved
                            else:
                                yield from _finish(moved, alt)
                    elif index + 1 == len(seq):
                        if goal in ("depot", "base"):
                            yield moved
                        else:
                            yield from _finish(moved, alt)
                    else:
                        following.append(moved)
            if not following:
                break
            # Heuristic width, never a dominance claim about distinct maps or packs.
            following.sort(key=lambda b: (b.tick, b.calls, -(b.rig.fuel + CELL_FU*b.rig.items[0]),
                                          -(b.rig.hull + KIT_HP*b.rig.items[1]), b.actions[-1]["seq"]))
            labels = following[:width]
