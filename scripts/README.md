# Scripts

Maintenance and analysis tools that are not part of the `deephaul` package. Run them from the repo root with the
repo's virtualenv; the usage is in each file's docstring or `--help`.

| path | what it is |
|---|---|
| `dh03/` | the dh-0.3 rules release: `build_rules.py` writes `pilot/RULES_dh03*.md` and `pilot/step_dh03.txt`; parity dumps and comparisons against dh-0.2.1; the scripted-bot and planner checks; the planner floor; `upper_bound_lp.py` (UB_transport in exact arithmetic, needs `.venv_lp`) |
| `export_site/` | helpers of the website export: `rules.py` (the public dh-0.3 game numbers) and `play_fixtures.py` (public fields of the Play fixtures) |
| `plan_recall_replay.py SRC_TREE` | replays the round 1 planner runs (`planner_R1/` under `DH_RUNS`) on a source tree's engine and counts the recalls they used |
| `clock_prearr_plan_check.py` | summarises the pre-arrival planner runs of the clock-change pilot; needs a checkout of that branch in `DH_CLOCKCF_CHECKOUT` |
