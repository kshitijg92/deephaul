# Results

The published results and the code that builds them from the game logs.

| path | what it is |
|---|---|
| `packet/` | the results packet: `RESULTS.md`, `CHECKS.md`, `PACKET_SUMMARY.md` and the JSON figures behind them (`figures.json`, `findings.json` with its provenance, archetypes, effort lines, release chart, highlight cards) |
| `packet/beliefs/` | the beliefs study: findings, figures and examples |
| `packet/watch_r2/` | the round 2 replays for the website (`replays_r2/`, `highlight_replays_r2/`) and the tools that build and check them (`build_tools/`; `verify.py` rebuilds them byte for byte) |
| `charts/` | the eight figures (`make_charts.py`), their data and the register of source values (`NUMBERS.md`) |
| `highlights/` | the highlight reel, its method and its verification (`verify_highlights.py`); `site_highlights.json` is the site's highlight list in the format the first site used (made outside the repo from `highlights.json`, kept here so the export can provide it) |
| `site_data/` | `export_site_data.py`, which builds the shared data file of the website from the game logs, its test and the editorial figures |

The build tools read the game logs from `DH_RUNS` (default `runs_build/pilot/`, not in the repo) and, where they
compare with the website, the export folder in `DH_SITE`.
