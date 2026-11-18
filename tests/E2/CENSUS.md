# Default generator census for dh-0.2.1

All 1,000 seeds from 0 through 999 passed §2.2 on attempt 0. The §2.3 structural release checks pass with **F = 0 rejected attempts, A = 1,000 tried attempts, F/A = 0%**, and an empty exhausted-seed list. This includes every dev seed from 0 through 127. Planner qualification is a later gate.

| Per accepted world | Census mean | §3.1 economic proxy |
|---|---:|---:|
| Total ore chunks | 218.861 | 232 |
| Occupied lode-vein tiles | 100.446 | 101 |
| Occupied crust and shelf vein tiles | 46.840 | 47 |
| Scatter chunks | 71.575 | 84 |
| Gross value at prior-mean list prices, cr | 15,174.493 | 15,613 |

Total ore ranged from 180 to 265 chunks, with median 219. The mean is 5.66% below the proxy. Scatter accounts for 12.425 of the 13.139 fewer mean chunks. The proxy omits scatter exclusions. The smallest lode-vein harvest was 72 chunks, above the required 60.

Counting every band coordinate, the lode averaged 13.892 cr/tile and the core 2.037 cr/tile. Every seed passed the integer density comparison. Complete spine fuel ranged from 468 to 762 fu, with median 629 and a linearly interpolated 99th percentile of 742.01. Every route passed the 840 fu certificate. The earlier geometry helper reported median 626, 99th percentile 737 and maximum 755 fu on 600 worlds.

The census JSON contains one row per seed. `attempt` is the zero-based accepted attempt, or null on exhaustion. Value fields ending in `_x2` store the integer sum of published lower and upper prices across all ore tiles in the named area.

The C0 handoff in `kat_worlds.json` covers seeds 0–3. It includes four byte-map digests and an ordered little-endian int16 spine digest per seed, plus raw rules, noise key, attempt and three indexed R0 scan lists. The supplementary whole-world digests and cell order are documented in E2-01. E3's integrated reading check is scheduled for wave 2.

One-core generation measured **62.56 worlds/s**, with **14.74 ms median** across seeds 0–99 after 1,000 warm-up worlds. The machine used an AMD Ryzen 7 7800X3D, Python 3.12.3 and NumPy 2.5.5. Timing covers `generate_world` alone. The §4.1 50 ms target applies to the integrated reset.

The census reproduced byte-for-byte under `PYTHONHASHSEED=41` and `1941745`. Run the following from the worktree root.

```sh
. .venv/bin/activate
python -m tests.E2.generator_evidence census | cmp - tests/E2/census_1000.json
python -m tests.E2.generator_evidence kat | cmp - tests/E2/kat_worlds.json
OPENBLAS_NUM_THREADS=1 taskset -c 3 python -m tests.E2.generator_evidence bench
```
