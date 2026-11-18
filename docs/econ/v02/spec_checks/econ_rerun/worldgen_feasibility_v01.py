"""Geometry-only feasibility check of the world-generation steps in docs/SPEC.md section 2.2.

This is a sanity check, NOT the game and NOT the worldgen module: it has no rules stream, no hazards
and no engine. It follows steps 2-7 and the structural checks of step 9 closely enough to answer:

  * how often does an attempt fail (vein placement, ore-count bounds, the fuel bound of check 9.4)?
  * do six lode veins fit once the spine has been forced off-centre by the keel gaps?
  * are the ore-tile count and the "deep is not richer" check comfortably inside their limits?

Run:  .venv/bin/python -B docs/econ/worldgen_feasibility.py [n_seeds]
"""
from __future__ import annotations

import heapq
import sys
from collections import Counter

import numpy as np

from v0_constants import *  # noqa: F401,F403

OPEN, SNOW, ICE, ROCK, SLAB, VENT, CORE, RUBBLE, KEEL = 1, 2, 3, 4, 5, 6, 7, 8, 9
CODE = {"snow": SNOW, "ice": ICE, "rock": ROCK, "slab": SLAB, "vent": VENT, "core": CORE}
NAME = {v: k for k, v in CODE.items()}
COMPONENT = {"rules": 1, "terrain": 2, "keel": 3, "air": 4, "vein": 5, "ore": 6, "hazard": 7}
MIX_PM = {"crust": [("snow", 700), ("ice", 300)], "shelf": [("snow", 150), ("ice", 550), ("rock", 300)],
          "lode": [("ice", 200), ("rock", 550), ("slab", 250)], "core": [("core", 600), ("slab", 400)]}
POCKETS = {"crust": 3, "shelf": 5, "lode": 4, "core": 6}
# per band: min Chebyshev distance of every blob tile (and so of the centre) to S, min |cx - 16|, rows
VEIN_SPEC = {band: (dist, VEIN_MIN_OFFSET[band], (3, 16) if band == "crust" else BAND_ROWS[band])
             for band, _cnt, _size, _fill, _mix, dist in VEINS}
PRIOR = {o: (lo + hi) / 2 for o, (_, _, (lo, hi)) in ORES.items()}
KEEL_ROWS = [y for a, z in KEEL_BANDS for y in range(a, z + 1)]


def stream(seed: int, comp: str, attempt: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, COMPONENT[comp], attempt])))


class AttemptFailed(Exception):
    pass


def strata(rng) -> np.ndarray:
    t = np.zeros((H, W), dtype=np.uint8)
    t[0, :] = OPEN
    t[FLOOR, :] = OPEN
    t[70:82, :] = VENT
    for band in ("crust", "shelf", "lode", "core"):
        a, z = BAND_ROWS[band]
        rows = z - a + 1
        L = rng.integers(0, 65535, size=((rows + 3) // 4 + 1, 9), endpoint=True).astype(np.int64)
        vals = []
        for yl in range(rows):
            for x in range(W):
                gx, fx, gy, fy = x // 4, x % 4, yl // 4, yl % 4
                v = ((4 - fx) * (4 - fy) * L[gy][gx] + fx * (4 - fy) * L[gy][gx + 1]
                     + (4 - fx) * fy * L[gy + 1][gx] + fx * fy * L[gy + 1][gx + 1])
                vals.append([int(v), a + yl, x])
        jit = rng.integers(0, 157286, size=len(vals), endpoint=True)
        for i, row in enumerate(vals):
            row[0] += int(jit[i])
        vals.sort()
        n = len(vals)
        for r, (_, y, x) in enumerate(vals):
            pm, acc = r * 1000 // n, 0
            for name, share in MIX_PM[band]:
                acc += share
                if pm < acc:
                    t[y, x] = CODE[name]
                    break
    return t


def keel(t: np.ndarray, rng) -> list[tuple[int, int]]:
    cands = list(range(1, 10)) + list(range(22, 30))
    gaps = []
    for a, z in KEEL_BANDS:
        t[a:z + 1, :] = KEEL
        g1 = cands[int(rng.integers(0, len(cands) - 1, endpoint=True))]
        while True:
            g2 = cands[int(rng.integers(0, len(cands) - 1, endpoint=True))]
            if abs(g1 - g2) >= 8:
                break
        for g in (g1, g2):
            t[a:z + 1, g:g + 2] = ROCK
        gaps.append((g1, g2))
    return gaps


def pockets(t: np.ndarray, rng, gaps) -> None:
    gap_cols = [(a, z, {g, g + 1, h, h + 1}) for (a, z), (g, h) in zip(KEEL_BANDS, gaps)]
    for band, count in POCKETS.items():
        ya, yz = BAND_ROWS[band]
        for _ in range(count):
            for _try in range(20):
                cx, cy = int(rng.integers(1, 30, endpoint=True)), int(rng.integers(ya, yz, endpoint=True))
                a, b = int(rng.integers(1, 4, endpoint=True)), int(rng.integers(1, 3, endpoint=True))
                tiles = [(x, y) for y in range(cy - b, cy + b + 1) for x in range(cx - a, cx + a + 1)
                         if 0 <= x < W and ((x - cx) * b) ** 2 + ((y - cy) * a) ** 2 <= (a * b) ** 2]
                bad = False
                for x, y in tiles:
                    if y <= 2 or y >= 116 or y < ya or y > yz or any(abs(y - k) <= 1 for k in KEEL_ROWS):
                        bad = True
                    if y <= 6 and 15 <= x <= 17:
                        bad = True
                    for ka, kz, cols in gap_cols:
                        if ka - 1 <= y <= kz + 1 and x in cols:
                            bad = True
                if not bad:
                    for x, y in tiles:
                        t[y, x] = OPEN
                    break


def spine(t: np.ndarray) -> set[tuple[int, int]]:
    cost = lambda c: 1 if c == OPEN else dig_ticks(TERRAIN[NAME[c]][1], 10)
    best = {(16, 0): (0, 0)}
    prev: dict = {}
    pq = [(0, 0, 0, 16)]
    while pq:
        c, steps, y, x = heapq.heappop(pq)
        if best.get((x, y), (1 << 60, 0)) < (c, steps):
            continue
        if y == FLOOR:
            S, cur = set(), (x, y)
            while cur in prev:
                S.add(cur)
                cur = prev[cur]
            S.add((16, 0))
            return S
        for dx, dy in ((0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and ny < H) or t[ny, nx] == KEEL:
                continue
            nc = (c + cost(t[ny, nx]), steps + 1)
            if nc < best.get((nx, ny), (1 << 60, 0)):
                best[(nx, ny)] = nc
                prev[(nx, ny)] = (x, y)
                heapq.heappush(pq, (nc[0], nc[1], ny, nx))
    raise AttemptFailed("no spine")


def veins(t: np.ndarray, S: set, rng) -> tuple[np.ndarray, np.ndarray, list]:
    ore = np.zeros((H, W), dtype=np.uint8)
    vid = np.zeros((H, W), dtype=np.uint8)
    names = list(ORES)
    sx = np.full((H, W), 99, dtype=np.int32)          # Chebyshev distance to the spine
    for (px, py) in S:
        ys, xs = np.ogrid[:H, :W]
        sx = np.minimum(sx, np.maximum(np.abs(xs - px), np.abs(ys - py)))
    info, k = [], 0
    for band, cnt, (s0, s1), fill, mix, _dist in VEINS:
        dist, off, (ra, rz) = VEIN_SPEC[band]
        centres: list[tuple[int, int]] = []
        types = []
        for i in range(cnt):
            k += 1
            typ = names[[names.index(o) for o in mix][int(rng.choice(len(mix), p=list(mix.values())))]]
            size = int(rng.integers(s0, s1, endpoint=True))

            def ok(x, y):
                if not (ra <= y <= rz and 0 <= x < W) or t[y, x] in (OPEN, KEEL) or sx[y, x] < dist or vid[y, x]:
                    return False
                nb = vid[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
                return not np.any((nb != 0) & (nb != k))

            elig = [(x, y) for y in range(ra, rz + 1) for x in range(W)
                    if ok(x, y) and abs(x - 16) >= off
                    and (band != "lode" or all(max(abs(x - cx), abs(y - cy)) >= LODE_CENTRE_SEPARATION for cx, cy in centres))]
            placed = False
            for _try in range(50):
                if not elig:
                    break
                cx, cy = elig[int(rng.integers(0, len(elig) - 1, endpoint=True))]
                blob = [(cx, cy)]
                vid[cy, cx] = k
                while len(blob) < size:
                    fr = sorted({(y + dy, x + dx) for x, y in blob for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                                 if (x + dx, y + dy) not in blob and ok(x + dx, y + dy)})
                    if not fr:
                        break
                    y, x = fr[int(rng.integers(0, len(fr) - 1, endpoint=True))]
                    blob.append((x, y))
                    vid[y, x] = k
                if len(blob) >= s0:
                    placed = True
                    break
                for x, y in blob:
                    vid[y, x] = 0
            if not placed:
                raise AttemptFailed(f"vein placement ({band})")
            centres.append((cx, cy))
            types.append(typ)
            for x, y in blob:
                if rng.integers(0, 99, endpoint=True) < 80:
                    ore[y, x] = names.index(typ) + 1
            info.append((band, typ, len(blob), cx))
    return ore, vid, info


def scatter(t, ore, vid, rng) -> None:
    names = list(ORES)
    pm = {"crust": 30, "shelf": 30, "lode": 20, "core": 25}
    for band, p in pm.items():
        a, z = BAND_ROWS[band]
        mix = SCATTER_MIX[band]
        for y in range(max(a, 3), z + 1):
            for x in range(W):
                if t[y, x] in (OPEN, KEEL) or vid[y, x]:
                    continue
                if rng.integers(0, 999, endpoint=True) < p:
                    ore[y, x] = names.index(list(mix)[int(rng.choice(len(mix), p=list(mix.values())))]) + 1


def one_attempt(seed: int, attempt: int) -> dict:
    t = strata(stream(seed, "terrain", attempt))
    gaps = keel(t, stream(seed, "keel", attempt))
    pockets(t, stream(seed, "air", attempt), gaps)
    S = spine(t)
    ore, vid, info = veins(t, S, stream(seed, "vein", attempt))
    scatter(t, ore, vid, stream(seed, "ore", attempt))
    n_ore = int((ore > 0).sum())
    lode_ore = int(((ore > 0) & (vid > 6)).sum())
    if not 150 <= n_ore <= MAX_ORE_TILES:
        raise AttemptFailed("ore count")
    if lode_ore < 60:
        raise AttemptFailed("lode vein ore < 60")
    names = list(ORES)
    val = lambda a, z: sum(PRIOR[names[o - 1]] for o in ore[a:z + 1].ravel() if o) / ((z - a + 1) * W)
    if val(*BAND_ROWS["core"]) > val(*BAND_ROWS["lode"]):
        raise AttemptFailed("deep richer")
    fuel = sum(TERRAIN[NAME[t[y, x]]][2][1] for (x, y) in S if 70 <= y <= 118 and t[y, x] != OPEN)
    if fuel > 800:
        raise AttemptFailed("spine fuel at max burn > 800")
    lode = [i for i in info if i[0] == "lode"]
    return dict(n_ore=n_ore, lode_ore=lode_ore, fuel=fuel, spine=len(S),
                lode_left=sum(1 for i in lode if i[3] < 16), lode_types=len({i[1] for i in lode}))


def main(n: int) -> int:
    attempts, fails, stats, unsolved = [], Counter(), [], 0
    for seed in range(n):
        for attempt in range(8):
            try:
                stats.append(one_attempt(seed, attempt))
                attempts.append(attempt)
                break
            except AttemptFailed as e:
                fails[str(e)] += 1
        else:
            unsolved += 1
    total = len(attempts) + sum(fails.values())
    q = lambda key, p: float(np.percentile([s[key] for s in stats], p))
    print(f"seeds {n}; attempts run {total}; failed attempts {sum(fails.values())} ({sum(fails.values()) / total:.1%}): {dict(fails)}")
    print(f"seeds needing more than one attempt: {sum(1 for a in attempts if a > 0)}; seeds unsolved after 8 attempts: {unsolved}")
    print(f"ore tiles: min {q('n_ore', 0):.0f} / median {q('n_ore', 50):.0f} / max {q('n_ore', 100):.0f} (limits 150..{MAX_ORE_TILES})")
    print(f"lode-vein ore tiles: min {q('lode_ore', 0):.0f} / median {q('lode_ore', 50):.0f} / max {q('lode_ore', 100):.0f} (minimum 60)")
    print(f"spine fuel rows 70-118 at max burn: median {q('fuel', 50):.0f} / max {q('fuel', 100):.0f} (limit 800)")
    print(f"spine length: median {q('spine', 50):.0f} / max {q('spine', 100):.0f} tiles")
    print(f"lode veins left of the spawn column, per seed: {dict(sorted(Counter(s['lode_left'] for s in stats).items()))}")
    print(f"distinct lode vein types per seed (before the >=3 redraw rule): {dict(sorted(Counter(s['lode_types'] for s in stats).items()))}")
    print(f"RESULT wg_fail_rate = {sum(fails.values()) / total:.4f}")
    print(f"RESULT wg_unsolved = {unsolved}")
    print(f"RESULT wg_seeds = {n}")
    print(f"RESULT wg_ore_min = {q('n_ore', 0):.0f}")
    print(f"RESULT wg_lode_min = {q('lode_ore', 0):.0f}")
    print(f"RESULT wg_ore_median = {q('n_ore', 50):.0f}")
    print(f"RESULT wg_ore_max = {q('n_ore', 100):.0f}")
    print(f"RESULT wg_fuel_max = {q('fuel', 100):.0f}")
    ok = unsolved == 0 and sum(fails.values()) / total <= 0.10
    print("PASS" if ok else "FAIL", "(no unsolved seed and at most 10% failed attempts)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 200))
