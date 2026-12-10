# Results

The published results and the code that builds them from the game logs.

| path | what it is |
|---|---|
| `LEADERBOARD.md` | the leaderboard, Round 2 and Round 1 (written by `pilot/rescore.py`) |
| `published_table.json` | every value of the leaderboard, per setup and per map; `pilot/rescore.py` recomputes it from the game logs |
| `round2/` | the Round 2 seeds, salt and hash commitment with the check script, the maps' upper bounds (`pilot/compute_ub.py` recomputes them) and the scripted bot's results |
| `packet/` | the results packet: the JSON figures (`figures.json`, `findings.json` with its provenance, archetypes, effort lines, release chart, highlight cards); `cost_per_score.json` (each setup's cost at list prices against its score), `replay_exam2_sets.json` (version 2 of the replay exam per answer set and state) and `headroom.json` (the best recorded game on each map against its ceiling) are rebuilt from the log dataset by `scripts/build_cost_per_score.py --data DATA`, `scripts/build_replay_exam2_sets.py --data DATA` and `scripts/build_headroom.py DATA/table` ([`docs/REPRODUCE.md`](../docs/REPRODUCE.md), section 3) |
| `packet/watch_r2/` | the round 2 replays for the website (`replays_r2/`, `highlight_replays_r2/`) and the tools that build and check them (`build_tools/`; `verify.py` rebuilds them byte for byte) |
| `charts/` | the eight figures (`make_charts.py`), their data and the register of source values (`NUMBERS.md`) |
| `highlights/` | the highlight reel; `site_highlights.json` is the site's highlight list in the format the first site used (made outside the repo from `highlights.json`, kept here so the export can provide it) |
| `site_data/` | `export_site_data.py`, which builds the shared data file of the website from the game logs |

The build tools read the game logs from `DH_RUNS` (default `runs_build/pilot/`, not in the repo) and, where they
compare with the website, the export folder in `DH_SITE`.
