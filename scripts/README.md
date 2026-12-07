# Scripts

Maintenance and analysis tools that are not part of the `deephaul` package. Run them from the repo root with the
repo's virtualenv; the usage is in each file's docstring or `--help`.

| path | what it is |
|---|---|
| `dh03/` | the dh-0.3 rules release: `build_rules.py` writes `pilot/RULES_dh03*.md` and `pilot/step_dh03.txt`; parity dumps and comparisons against dh-0.2.1; the scripted-bot and planner checks; the planner floor; `upper_bound_lp.py` (UB_transport in exact arithmetic, needs `.venv_lp`) |
| `export_site.py` | the website export: everything the site needs from this repo and the game logs, deterministic, leak-scanned, every replay re-played; `--check DIR` compares with an earlier export (usage in its docstring) |
| `export_site/` | its helpers: `rules.py` (the public dh-0.3 game numbers), `play_fixtures.py` (the Play page's recorded fixtures), `race.py` (the landing race), `check_replays.py` (re-plays an export through its own engine copy) |
| `plan_recall_replay.py SRC_TREE` | replays the round 1 planner runs (`planner_R1/` under `DH_RUNS`) on a source tree's engine and counts the recalls they used |
| `clock_prearr_plan_check.py` | summarises the pre-arrival planner runs of the clock-change pilot; needs a checkout of that branch in `DH_CLOCKCF_CHECKOUT` |
