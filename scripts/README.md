# Scripts

Maintenance and analysis tools that are not part of the `deephaul` package. Run them from the repo root with the
repo's virtualenv; the usage is in each file's docstring or `--help`.

| path | what it is |
|---|---|
| `dh03/` | the dh-0.3 rules release: `build_rules.py` writes `pilot/RULES_dh03*.md` and `pilot/step_dh03.txt`; parity dumps and comparisons against dh-0.2.1; the scripted-bot and planner checks; `upper_bound_lp.py` (UB_transport in exact arithmetic, needs `.venv_lp`) |
| `export_site.py` | the website export: everything the site needs from this repo and the game logs, deterministic, leak-scanned, every replay re-played; `--check DIR` compares with an earlier export (usage in its docstring) |
| `check_packet.py` | compares the leaderboard numbers repeated in `results/packet/` with `results/published_table.json`; with `--data`, also recomputes the packet rows from games outside the table, the replay-exam figures (both versions of the exam) and the highlight cards from the game logs |
| `build_cost_per_score.py` | builds `results/packet/cost_per_score.json` from the game logs (`--data DATA`): each game's logged tokens at list prices, against the score; `--check` compares a rebuild with the file and reproduces the costs `figures.json` prints |
| `build_replay_exam2_sets.py` | builds `results/packet/replay_exam2_sets.json` from `logs/replay_exam2/` (`--data DATA`): version 2 of the replay exam per answer set and per state; `--check` compares a rebuild with the file |
| `build_headroom.py` | builds `results/packet/headroom.json` from the dataset's `table/` folder: the best recorded game on each map against the map's ceiling |
| `ollama_stub.py` | a stand-in for an Ollama server with fixed replies, to run the model harness offline (usage in its docstring) |
| `export_site/` | its helpers: `rules.py` (the public dh-0.3 game numbers), `play_fixtures.py` (the Play page's recorded fixtures), `race.py` (the landing race), `check_replays.py` (re-plays an export through its own engine copy) |
