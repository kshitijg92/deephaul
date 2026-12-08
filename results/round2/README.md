# Round 2 maps

Round 2 is 16 maps. Their seeds were fixed, and committed to by a SHA-256 hash, before any model played them.

| file | what it is |
|---|---|
| `seeds.txt` | the 16 seeds, in map order (map 1 is the first line) |
| `salt.txt` | the salt hashed with the seeds |
| `COMMITMENT.txt` | the SHA-256 of the sorted seeds (one per line) followed by the salt |
| `verify_commitment.py` | recomputes the hash from `seeds.txt` and `salt.txt` and compares it with `COMMITMENT.txt` |
| `ub_market.json` | `UB_market` of each map (keyed by the first seven digits of the seed), the denominator of Haul / UB_market |
| `bot_results.csv` | the scripted bot's game on each map: outcome, Haul, Haul / UB_market, ticks, calls |

Check the commitment:

```
python results/round2/verify_commitment.py
```

It prints `Verified SHA-256: 92f12f8ab98f26586e19ddd1cb72d09b17f9da3992e31a15eb3ed15531774f6b` and fails with an
assertion if a seed or the salt does not match.

Replay the bot's game on any map, for example map 3:

```
python pilot/run_pilot.py expert acceptance 5454311876857534423 fog out/r2 --rules dh-0.3
```

The summary row it prints (`"outcome": "arrived", "haul": 6000, "ticks": 2730, "calls": 258`) matches the map's row
in `bot_results.csv`.
