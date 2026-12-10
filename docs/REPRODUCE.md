# Reproduce the results

Everything below runs on a laptop from a checkout and a copy of the game-log dataset,
[`kshgupta1/deephaul-logs`](https://huggingface.co/datasets/kshgupta1/deephaul-logs) on Hugging Face (41 folders of
game logs and two of decision-replay exam records, about 0.84 GB). Get it with
`git clone https://huggingface.co/datasets/kshgupta1/deephaul-logs` (git-lfs) or with `rescore.py --download`
below. In the commands, `DATA` is the folder that holds its `logs/`.

## 1. The leaderboard table (a minute)

```
python pilot/rescore.py --data DATA          # or --download (pip install huggingface_hub)
```

It runs `results/site_data/export_site_data.py` on the logs, compares every value with
`results/published_table.json`, prints the leaderboard (`results/LEADERBOARD.md`) and ends with

```
MATCH: 72 model setups and 2 bot rows, 1627 games; every value is identical to results/published_table.json
```

or lists the values that differ and exits with status 1. `--check-files` first checks every dataset file against
the dataset's `MANIFEST.tsv`; `--out DIR` keeps the full export.

## 2. The score's denominator

```
python pilot/compute_ub.py r2                # and r1
```

recomputes `UB_market` for the 16 maps of the round with the engine and compares each value with the published one
(`results/round2/ub_market.json` for Round 2, the table in `pilot/arm_table.py` for Round 1): 16 of 16 identical.

## 3. The results packet

```
python scripts/check_packet.py --data DATA
```

compares the leaderboard numbers repeated in `results/packet/` (the landing-page leaderboard, the chart rows, the rank
figure, the effort lines, the release cohort and the release chart: 664 values) with the published table. With
`--data` it also recomputes from the game logs the packet rows whose games are outside the table's folders (the rank
figure's DeepSeek V4.1 Flash and GLM 5.3 Flash with both notes, from `R2_pplx_fullclock1`; GPT-6.2 Astra through the
OpenAI API in Round 1, from `R1api_parity`), the GPT-6.2 Astra (low) replay figure (`R2_effort_rep2_fix`), the
replay-exam figure (`logs/replay_exam/`), the numbers of version 2 of the replay exam (`money_time.json`
`departure_v2`, from `logs/replay_exam2/`), the counts of both versions where the packet's replay texts quote them,
and every highlight card in `results/highlights/highlights.json` (results, key facts, quotes and the "why" values,
from the summary rows and call logs): 607 more values. Without `--data` it checks the 664 and lists the rows it needs
the logs for.

Three packet files are built by scripts in this repository; each rebuilds its file from the dataset:

```
python scripts/build_cost_per_score.py --data DATA --check
python scripts/build_replay_exam2_sets.py --data DATA --check
python scripts/build_headroom.py DATA/table          # rewrites results/packet/headroom.json; git diff shows any change
```

`cost_per_score.json` prices each game's logged tokens at list prices and sets the cost against the score; `--check`
compares a rebuild with the committed file (1,531 values, 0 differ) and also reproduces every cost that
`figures.json` prints (the speed and cost rows, the cost basis and price table, the Round 1 OpenRouter costs: 76
values, 0 differ). `replay_exam2_sets.json` is version 2 of the replay exam per answer set and per state, scored again
from the recorded replies (2,024 values, 0 differ; its totals must equal `money_time.json` `departure_v2`).
`headroom.json` is the best recorded game on each map against the map's ceiling, from the dataset's
`table/games.csv`. Without `--check` the first two rewrite their file. The other numbers of the packet (Round 1
blocks, timings, archetypes, the rest of money and time, the heat gate, probe figures) were computed by scripts that
are not in this repository; no script here re-derives them.

## 4. The charts

```
DH_RUNS=DATA/logs python pilot/make_chart_data.py /tmp/charts_data.json   # compare with results/charts/charts_data.json
cd results/charts && MPLCONFIGDIR=./.mpl python make_charts.py            # needs matplotlib; redraws every chart
```

`make_charts.py` redraws the SVG and PNG files and `NUMBERS.md` byte for byte from `charts_data.json`. Recomputing
`charts_data.json` from the dataset reproduces every value except one row: the Round 1 two-game row of Claude
Fable 5.2, which the chart marks "incomplete" because it was drawn when 9 of the 16 second games existed (the dataset
has all 16, so the recomputed row differs in 13 values).

## 5. Readouts

The readout scripts in `pilot/` (`readout_*.py`) print the readings behind the published figures: the comparisons
between setups with their sign tests, and descriptive figures per setup. Point them at the dataset with `DH_RUNS`,
for example

```
DH_RUNS=DATA/logs python pilot/readout_r2_codex.py
DH_RUNS=DATA/logs python pilot/readout_pplx_note.py
```

All ten run on the dataset and read all 16 maps of every arm they compare. `readout_pplx.py` prints the DeepSeek
V4.1 Flash effort comparisons of `results/packet/effort_lines.json` (Round 2, low to xhigh). The decision-replay
exam's records are in the dataset's `logs/replay_exam/`; this summarises one of them:

```
python pilot/replay_exam.py table DATA/logs/replay_exam/R2_fable_s2ctl.jsonl
```

Version 2 of the exam asks at the final departure from base with the budget raised from 3,000 to 4,000 ticks; its
records are in `logs/replay_exam2/`, seven sets from five models:

```
python pilot/replay_exam2.py table DATA/logs/replay_exam2
python pilot/check_replay_exam2.py --data DATA
```

The first prints every set and ends with the totals the results packet quotes: 110 states; "return to base again"
in 0 of 329 scored answers with the budget unchanged and in 2 of 329 with it raised; a median shift of the planned
arrival of 0 ticks, between −10 and +30 by set. The second rebuilds prompts of the exam from the game logs, checks
that the unchanged and the raised prompt differ in the budget only, and scores every recorded answer again from its
reply.

## 6. Replays

The engine is deterministic, so a logged game can be replayed from its actions. `pilot/replay_decisions.py`
rebuilds every prompt of a game and checks the prompt sizes and the rig's state after every call against the log:

```
python pilot/replay_decisions.py verify DATA/logs/R2 codex_gpt-6.2-astra_high_14861155879153014133_fog_dh03
```

## 7. Round 2 was sealed

The 16 Round 2 seeds were fixed and committed to by a SHA-256 hash before any model played them. The seeds, the salt
and the commitment are in `results/round2/`; this checks them:

```
python results/round2/verify_commitment.py
```

It prints `Verified SHA-256: 92f12f8ab98f26586e19ddd1cb72d09b17f9da3992e31a15eb3ed15531774f6b`.

## 8. Play new games

Any game can be played again with the harness (`pilot/run_pilot.py`, see the README). Model replies are not
deterministic, so a new game of a model will not repeat a logged one; the scripted bot's games do repeat exactly.
