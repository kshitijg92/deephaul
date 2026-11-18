"""Run with PYTHONPATH=. python tests/E4/benchmark_pathing.py."""

from dataclasses import replace
import os
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np

from deephaul.core import constants as C
from deephaul.core.pathing import plan_path
from deephaul.testing import stub_engine


def _known_views():
    config = stub_engine.make_config(variant="full")
    view = stub_engine.knowledge_view(stub_engine.reset(0, config))
    view = replace(view, rig=replace(view.rig, tiers=(4, 4, 4, 2, 0), fuel=1100))
    prof = C.profile(view.profile)
    rng = np.random.default_rng(0)
    terrain = view.know.terrain_k.copy()
    for (_, first, last), codes in zip(prof.bands, prof.band_terrains, strict=True):
        terrain[first:last + 1] = rng.choice(codes, size=(last - first + 1, prof.width))
    for rows in prof.keel_rows:
        terrain[list(rows)] = 9
        for gap in (4, 26):
            terrain[list(rows), gap:gap + C.KEEL_GAP_WIDTH] = 4
    ore = np.zeros_like(terrain)
    ore_tiles = (rng.random(terrain.shape) < 0.05) & (terrain >= 2) & (terrain <= 7) & (terrain != 6)
    ore[ore_tiles] = rng.integers(1, len(C.ORE_MASS) + 1, size=ore_tiles.sum())
    return view, replace(view, know=replace(view.know, terrain_k=terrain, ore_k=ore))


def main():
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    print(f"{platform.machine()}, CPU {cpu}, Python {platform.python_version()}, NumPy {np.__version__}")
    open_view, mixed_view = _known_views()
    for _ in range(1000):
        plan_path(mixed_view, (17, 10))

    for label, view, target in (
        ("open depot", open_view, (31, 119)),
        ("mixed near", mixed_view, (17, 10)),
        ("mixed mid-depth", mixed_view, (27, 56)),
        ("mixed depot", mixed_view, (31, 119)),
    ):
        times = []
        for _ in range(100):
            start = perf_counter_ns()
            estimate = plan_path(view, target)
            times.append(perf_counter_ns() - start)
            assert estimate is not None
        print(f"{label} {target} · {estimate['steps']} steps · {median(times) / 1e6:.3f} ms median")


if __name__ == "__main__":
    main()
