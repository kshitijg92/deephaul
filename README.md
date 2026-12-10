# DeepHaul

Website: [deephaul.kshitijg92.com](https://deephaul.kshitijg92.com)

DeepHaul is a turn-based mining game with hidden information, built as a planning benchmark for language models.
A rig drills down through an ice moon, mines and sells ore, buys upgrades, and must reach the Floor Depot at the
bottom before its time, fuel or hull runs out.

- **Hidden map.** 32 × 120 tiles; a tile is seen only when the rig is close or scans it. Gas pockets and cave-ins
  hide in the rock, and scan readings are sometimes wrong.
- **Tight budgets.** 3,000 ticks, 400 actions, fuel, hull, cargo space and credits. Climbing with cargo costs extra.
- **Arrive or score zero.** A game's score, its **Haul**, is the credits held on arrival plus what the depot pays for
  the cargo.
- **Deterministic per seed.** Players can be compared on the same map, and a logged game replays exactly.

On every call a model sees the rules, the current observation, the results of its last actions and its own notes,
and replies with one action (which may be a sequence of moves). The rules are in
[`docs/HOW_TO_PLAY.md`](docs/HOW_TO_PLAY.md) and [`docs/RULES.md`](docs/RULES.md); the engine follows
[`docs/SPEC.md`](docs/SPEC.md).

## Results

Round 2 is 16 maps whose seeds were committed by hash before any model played them. The score is mean Haul ÷
`UB_market`, a per-map upper bound that ignores time, fuel and transport (so 1.0 is not reachable). Maps weigh
equally; ± is one standard error. A setup is the model, its reasoning effort, how it was reached, and the hint file
from `pilot/hints/`, if any.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/charts/charts/readme_leaderboard_dark.png">
  <img alt="Round 2 leaderboard: mean Haul / UB_market with one standard error for each of the 21 setups, from 0.566 (GPT-6.2 Astra, high, fullclock1 hint) down to 0.001 (Claude Opus 5.5, low). The table below has the same numbers." src="results/charts/charts/readme_leaderboard_light.png" width="900">
</picture>

| # | Setup | Maps | Games | Arrived | Haul / UB_market | Mean Haul |
|---:|---|---:|---:|---:|---:|---:|
| 1 | GPT-6.2 Astra · high · Codex CLI · fullclock1 | 16 | 32 | 31 | 0.566 ± 0.037 | 13,506 |
| 2 | GPT-6.2 Astra · high · Codex CLI · clock1 | 16 | 32 | 31 | 0.502 ± 0.042 | 11,848 |
| 3 | GPT-6.2 Astra · xhigh · Codex CLI | 16 | 32 | 29 | 0.398 ± 0.058 | 9,531 |
| 4 | GPT-6.2 Astra · high · Codex CLI · hold1 | 16 | 32 | 32 | 0.397 ± 0.040 | 8,911 |
| 5 | Claude Fable 5.2 · high · Claude CLI | 16 | 32 | 32 | 0.349 ± 0.037 | 7,238 |
| 6 | GPT-6.2 Astra · high · Codex CLI | 16 | 32 | 31 | 0.327 ± 0.047 | 7,294 |
| 7 | GPT-6.2 Sol · xhigh · Codex CLI | 16 | 32 | 32 | 0.267 ± 0.044 | 6,301 |
| 8 | Claude Opus 5.5 · xhigh · Claude CLI | 16 | 32 | 32 | 0.210 ± 0.032 | 4,828 |
| 9 | GPT-6.2 Astra · medium · Codex CLI | 16 | 32 | 29 | 0.203 ± 0.034 | 4,227 |
| 10 | GPT-6.2 Sol · high · Codex CLI | 16 | 32 | 31 | 0.176 ± 0.025 | 3,831 |
| 11 | GPT-6.2 Astra · low · Codex CLI | 16 | 32 | 27 | 0.157 ± 0.036 | 3,006 |
| 12 | acceptance · default · scripted bot | 16 | 16 | 13 | 0.114 ± 0.035 | 2,252 |
| 13 | GPT-6 Astra · high · Codex CLI | 16 | 32 | 31 | 0.101 ± 0.027 | 2,229 |
| 14 | perplexity/deepseek-v4.1-flash · high · Perplexity API | 16 | 32 | 24 | 0.047 ± 0.017 | 1,157 |
| 15 | perplexity/deepseek-v4.1-flash · xhigh · Perplexity API | 16 | 32 | 24 | 0.032 ± 0.010 | 741 |
| 16 | Claude Opus 5.5 · high · Claude CLI | 16 | 32 | 31 | 0.030 ± 0.006 | 768 |
| 17 | perplexity/glm-5.3-flash · high · Perplexity API | 16 | 32 | 10 | 0.030 ± 0.011 | 809 |
| 18 | perplexity/deepseek-v4.1-flash · medium · Perplexity API | 16 | 32 | 21 | 0.028 ± 0.010 | 748 |
| 19 | Claude Sonnet 5.5 · high · Claude CLI | 16 | 32 | 12 | 0.004 ± 0.001 | 99 |
| 20 | perplexity/deepseek-v4.1-flash · low · Perplexity API | 16 | 16 | 8 | 0.004 ± 0.002 | 110 |
| 21 | Claude Opus 5.5 · low · Claude CLI | 16 | 16 | 2 | 0.001 ± 0.001 | 60 |

A row is a setup, not a model: access path, effort and hint all change the result. Sixteen maps is a small sample, a
setup's games were not all played on the same day, and the table does not show which gaps are reliable. Round 1 is in
[`results/LEADERBOARD.md`](results/LEADERBOARD.md), every value in
[`results/published_table.json`](results/published_table.json), and the figures and other numbers in
[`results/`](results/README.md).

## Beyond the leaderboard

The repository also includes:

- **Forecasting probes.** At set points the harness asks the model for the fuel it needs to reach the surface, the
  chance of a hazard and the value of its hold, and scores the hazard forecasts with Brier scores
  ([`deephaul/harness/probes.py`](deephaul/harness/probes.py), [chart](results/charts/charts/probes_light.png)).
- **A decision-replay exam.** Decision points are rebuilt exactly from a model's own logged games and asked again
  with one value changed (more credits, a later clock), to test whether the plan responds
  ([`pilot/replay_exam.py`](pilot/replay_exam.py), [chart](results/charts/charts/replay_exam_light.png)).
  Version 2 asks at the final departure from base with the time limit raised from 3,000 to 4,000 ticks wherever the
  prompt shows it: 2 of 329 answers planned another trip to base, and the planned arrival moved by a median of 0
  ticks ([`pilot/replay_exam2.py`](pilot/replay_exam2.py)).
- **Effort and hint sweeps.** The same model at several reasoning efforts, and with short designer's notes added to
  the rules ([`pilot/hints/`](pilot/hints), [chart](results/charts/charts/effort_light.png)). On Round 2, DeepSeek
  V4.1 Flash played all four efforts: it gained clearly from low to high, and medium, high and xhigh show no clear
  difference from each other ([`results/packet/effort_lines.json`](results/packet/effort_lines.json)).
- **Clairvoyant planners and the score's bound.** Two search planners that see the whole map, written separately so
  they check each other ([`deephaul/planners/`](deephaul/planners)), and
  [`pilot/compute_ub.py`](pilot/compute_ub.py), which computes the per-map bound the score is divided by.
- **Models writing bots.** Seven models wrote 27 bots, each in one offline session, scored on Round 2 like any other
  player: 8 beat the scripted bot, and both DeepSeek V4.1 Flash bots scored 0 ([`studies/bot_writing/`](studies/bot_writing)).
- **Learned policies.** Reinforcement learning and imitation of the scripted bot, and a policy trained by an AI coding
  agent on its own, tested on 512 fresh maps ([`studies/learned_policies/`](studies/learned_policies)).
- **Weight-space programming.** An AI agent edits a trained network's weights by hand; in its first two sessions it
  compiled a hand-written controller into the weights instead ([`studies/weight_space/`](studies/weight_space)).

## Install

Python 3.12 or newer, on Linux ([`docs/INSTALL.md`](docs/INSTALL.md) has the details).

```
git clone https://github.com/kshitijg92/deephaul && cd deephaul
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
```

## Play a game

```
python pilot/run_pilot.py expert acceptance 5454311876857534423 fog out/demo --rules dh-0.3
```

The scripted bot (`expert`, configuration `acceptance`) plays Round 2 map 3 with the map hidden (`fog`; `full`
shows it) under the published rules. In about ten seconds it arrives with a Haul of 6000 after 2730 ticks and 258
calls, the same on every machine, and writes the summary row (`summary.jsonl`) and the call log (`*.calls.jsonl`)
to `out/demo`. The Round 2 seeds are in [`results/round2/seeds.txt`](results/round2/seeds.txt), and the bot's result
on each is in `results/round2/bot_results.csv`.

## Run a model

```
python pilot/run_pilot.py BACKEND MODEL SEED fog OUTDIR --rules dh-0.3 [--think EFFORT] [--hint pilot/hints/clock1.txt]
```

| Backend | Plays | Needs |
|---|---|---|
| `ollama` | a local model served by Ollama (`/api/chat`) | Ollama running; `OLLAMA_URL` overrides the default `http://127.0.0.1:11434/api/chat` |
| `llamacpp` | a local model served by llama.cpp's server | the server running |
| `claude`, `codex` | a model through the Claude Code or Codex command-line tool | the tool installed and logged in; each call runs it in an empty folder with a copy of the login and every tool disabled |
| `anthropic_api`, `openai_api`, `openrouter_api`, `perplexity_api` | a model through the vendor API | `pip install -e ".[bench]"` and a key (below) |

Always pass `--rules dh-0.3`, as the published games did; the default, `dh-0.2.1`, is the pilot's prompt on the
current engine. Model replies are not deterministic, so a new game will not repeat a logged one.

**Offline check, no model or keys.** `scripts/ollama_stub.py` stands in for an Ollama server, so the whole harness
runs. Its game ends after six fixed calls with `abandoned` in the summary row.

```
python scripts/ollama_stub.py &                          # listens on 127.0.0.1:11435
OLLAMA_URL=http://127.0.0.1:11435/api/chat \
  python pilot/run_pilot.py ollama stub 5454311876857534423 fog out/stub --rules dh-0.3 --probes 0
kill %1
```

**API keys** are read from `.secrets/api.env`, or the file named by `DH_API_KEYS`, never from the standard
variables: lines such as `DH_OPENAI_API_KEY=...` (also `DH_ANTHROPIC_API_KEY`, `DH_OPENROUTER_API_KEY`,
`DH_PERPLEXITY_API_KEY`). Each call's estimated cost goes to a ledger, and `DH_API_CAP_<PROVIDER>` (in dollars)
stops a game when the ledger reaches it.

## Reproduce the published numbers

The game logs are the dataset [`kshgupta1/deephaul-logs`](https://huggingface.co/datasets/kshgupta1/deephaul-logs)
on Hugging Face (CC BY 4.0). With a copy in `DATA`:

```
python pilot/rescore.py --data DATA          # recomputes the leaderboard and compares every value
```

It ends with `MATCH: 72 model setups and 2 bot rows, 1627 games; every value is identical to
results/published_table.json`. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) covers the rest (the score's denominator, the
results packet, charts, readouts, replays and the Round 2 seed check, `python results/round2/verify_commitment.py`),
and what cannot be reproduced.

## What is where

| Path | Contents |
|---|---|
| `deephaul/` | The package: engine (`core/`), game server, harness, search planners, baselines, tools |
| `docs/` | How to play, the rules, the specification and its errata, the API, install and reproduce guides |
| `pilot/` | The harness that played the models (`run_pilot.py`), API backends, hint files, and the table, chart and readout scripts |
| `results/` | The leaderboard, the published table, the results packet, the charts, the Round 2 seeds and commitment |
| `scripts/` | Rules-release tools, the website export, the packet check and the builders of three packet files, the Ollama stub |
| `studies/` | Studies beyond the leaderboard: models writing bots, learned policies, weight-space programming |
| `tests/` | Tests by module |

## Tests

```
pytest
```

Run it from a git checkout; it takes 15 to 25 minutes, and some tests need bubblewrap. A fresh install gives 1,888
passed, 20 skipped, 432 expected failures and no failures; 394 of the expected failures pin the earlier dh-0.2.1
rules. [`tests/README.md`](tests/README.md) explains every skip and expected failure.

## How AI tools were used

I designed the game's rules and maps, and designed and directed the evaluation. The game's code, the harness,
the evaluations and the analysis were built together with Claude and Codex.

## License and citation

The code is under the MIT license ([`LICENSE`](LICENSE)). The results, charts and game logs are under CC BY 4.0
([`LICENSE-docs`](LICENSE-docs)). To cite DeepHaul, use [`CITATION.cff`](CITATION.cff).
