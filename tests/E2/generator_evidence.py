"""Reproduce the E2 handoff with python -m tests.E2.generator_evidence {kat,census,bench}."""

import json
from dataclasses import asdict
from hashlib import sha256
from statistics import mean, median
import sys
from time import perf_counter_ns

import numpy as np

from deephaul.core import constants as C
from deephaul.core.canon import canon
from deephaul.core.hashing import state_record
from deephaul.core.rng import splitmix64
from deephaul.core.types import Config, UnsolvableSeed
from deephaul.core.worldgen import generate_world
from deephaul.testing.stub_engine import initial_state


def scans(world):
    sx, sy = C.DEFAULT.spawn
    radius = C.SCAN_R[0]
    readings = [[], [], []]
    for y, x in np.ndindex(world.terrain0.shape):
        if (x - sx)**2 + (y - sy)**2 > radius**2 or not 2 <= world.terrain0[y, x] <= 8:
            continue
        for i, scan in enumerate(readings):
            u = splitmix64(world.noise_key ^ (i << 40) ^ (y << 20) ^ x) % 1000
            positive = u >= C.FN_PERMILLE[0] if world.hazard0[y, x] else u < C.FP_PERMILLE[0]
            scan.append([x, y, int(positive)])
    return readings


def known_answer(seed):
    world = generate_world(seed, Config())
    maps = ("terrain0", "ore0", "hazard0", "vein_id0")
    hashes = {name: sha256(np.asarray(getattr(world, name), dtype="u1").tobytes(order="C")).hexdigest()
              for name in maps}
    hashes["spine"] = sha256(world.spine.astype("<i2").tobytes(order="C")).hexdigest()
    record = dict(seed=seed, attempt=world.attempt, rules=asdict(world.rules),
                  noise_key=world.noise_key, hashes=hashes, scans=scans(world))
    # The C0 state serializer supplies the complete §4.1 WorldRecord.
    encoded = state_record(initial_state(world, Config()))["world"]
    coords = [C.DEFAULT.spawn, (16, 3), (16, 74), tuple(world.spine[-1])]
    for layer in (world.vein_id0 >= 7, world.ore0 > 0, world.hazard0 == 1, world.hazard0 == 2):
        if layer.any():
            y, x = np.argwhere(layer)[0]
            coords.append((x, y))
    cells = [[int(x), int(y), *(int(getattr(world, name)[y, x]) for name in maps)] for x, y in coords]
    return record, dict(world_sha256=sha256(canon(encoded)).hexdigest(), cells=cells)


def census_row(seed):
    try:
        world = generate_world(seed, Config())
    except UnsolvableSeed:
        return dict(seed=seed, attempt=None)
    ore, veins = world.ore0, world.vein_id0
    prices = np.array([0, *(lo + hi for lo, hi in C.PRICE_RANGE)])
    bands = {name: slice(lo, hi + 1) for name, lo, hi in C.DEFAULT.bands}
    fuel = 0
    for x, y in world.spine[1:].tolist():
        t = int(world.terrain0[y, x])
        fuel += C.BURN_RANGE[t - 2][1] if y >= bands["vent"].start and 2 <= t <= 7 else 1
    return dict(seed=seed, attempt=world.attempt, chunks=int(np.count_nonzero(ore)),
                lode_vein=int(np.count_nonzero(ore[veins >= 7])),
                other_vein=int(np.count_nonzero(ore[(veins > 0) & (veins < 7)])),
                scatter=int(np.count_nonzero(ore[veins == 0])), spine_fuel=fuel,
                value_x2=int(prices[ore].sum()),
                lode_value_x2=int(prices[ore[bands["lode"]]].sum()),
                core_value_x2=int(prices[ore[bands["core"]]].sum()))


def census(rows):
    accepted = [r for r in rows if r["attempt"] is not None]
    exhausted = [r["seed"] for r in rows if r["attempt"] is None]
    failures = sum(r["attempt"] for r in accepted) + 8 * len(exhausted)
    attempts = len(accepted) + failures
    return dict(seeds=len(rows), accepted=len(accepted), F=failures, A=attempts,
                failure_rate=failures / attempts, exhausted_seeds=exhausted,
                structural_gate_passed=(50 * failures <= attempts and all(s >= 128 for s in exhausted)))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["kat"]:
            records, checks = zip(*(known_answer(seed) for seed in range(4)))
            print(json.dumps(dict(numpy=np.__version__, worlds=records, checks=dict(enumerate(checks))), indent=2))
        case ["census"]:
            rows = [census_row(seed) for seed in range(1000)]
            print('{\n  "summary": ' + json.dumps(census(rows)) + ',\n  "worlds": [')
            print(",\n".join("    " + json.dumps(row) for row in rows))
            print("  ]\n}")
        case ["bench"]:
            config = Config()
            for seed in range(1000):
                generate_world(seed, config)
            times = []
            for seed in range(100):
                start = perf_counter_ns()
                generate_world(seed, config)
                times.append(perf_counter_ns() - start)
            print(f"{1e9 / mean(times):.2f} worlds/s, median {median(times) / 1e6:.2f} ms")
        case _:
            raise SystemExit(__doc__)
