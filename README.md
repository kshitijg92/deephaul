# DeepHaul

DeepHaul is a turn-based mining game with hidden information, built as a planning benchmark for language models.
A rig drills down from the surface of an ice moon, mines ore, sells it, buys upgrades, and has to reach the Floor
Depot at the bottom of the map before its time, fuel or hull runs out.

What makes it a planning test:

- **The map is hidden.** It is 32 tiles wide and 120 deep, and a tile is known only after the rig gets close or
  scans it. Gas pockets and cave-ins hide inside rock; a scan gives readings about them that are sometimes wrong.
- **Everything is budgeted.** 3,000 ticks of time, 400 actions, fuel, hull, a cargo hold, credits. Going up with
  cargo costs extra.
- **Not arriving scores zero.** The score of a game, its **Haul**, is the credits held on arrival plus what the depot
  pays for the cargo. A player that mines too long gets nothing.
- **The game is deterministic given the seed**, so two players can be compared on the same map, and a logged game
  can be replayed exactly.

A model plays through a text interface: on every call it sees the rules, the current observation, the results of its
last actions and its own notes, and answers with one action (which may be a sequence of moves). The rules are in
[`docs/HOW_TO_PLAY.md`](docs/HOW_TO_PLAY.md) and [`docs/RULES.md`](docs/RULES.md); the engine was built from
[`docs/SPEC.md`](docs/SPEC.md).

This repository holds the engine, the model harness, the baselines (a scripted bot, search planners), the tests, the
published results, and the scripts that compute the results from the game logs.

## Results

Round 2 is 16 maps whose seeds were fixed and committed to by hash before any model played them. The number is the
mean of Haul divided by an upper bound for the map (`UB_market`, which ignores time, fuel and transport, so 1.0 is
not reachable). Each map has equal weight; ± is one standard error over maps. The setup names the model, its
reasoning effort, how it was reached, and the hint file from `pilot/hints/` if one was added to the rules.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/charts/charts/readme_leaderboard_dark.png">
  <img alt="Round 2 leaderboard: mean Haul / UB_market with one standard error for each of the 19 setups, from 0.566 (GPT-6.2 Astra, high, fullclock1 hint) down to 0.001 (Claude Opus 5.5, low). The table below has the same numbers." src="results/charts/charts/readme_leaderboard_light.png" width="900">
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
| 15 | Claude Opus 5.5 · high · Claude CLI | 16 | 32 | 31 | 0.030 ± 0.006 | 768 |
| 16 | perplexity/glm-5.3-flash · high · Perplexity API | 16 | 32 | 10 | 0.030 ± 0.011 | 809 |
| 17 | Claude Sonnet 5.5 · high · Claude CLI | 16 | 32 | 12 | 0.004 ± 0.001 | 99 |
| 18 | perplexity/deepseek-v4.1-flash · low · Perplexity API | 16 | 16 | 8 | 0.004 ± 0.002 | 110 |
| 19 | Claude Opus 5.5 · low · Claude CLI | 16 | 16 | 2 | 0.001 ± 0.001 | 60 |

The same table with Round 1 is in [`results/LEADERBOARD.md`](results/LEADERBOARD.md); every value behind it is in
[`results/published_table.json`](results/published_table.json). The figures and the other published numbers are in
[`results/`](results/README.md). Keep in mind:

- A row is one setup, not one model: the access path, the effort setting and the hint all change the result.
- Sixteen maps is a small sample, and the games of a setup were not all played on the same day.
- The table alone does not say which gaps between rows are reliable.

## Install

Python 3.12 or newer, on Linux. Full instructions, including what to do when `venv` is missing, are in
[`docs/INSTALL.md`](docs/INSTALL.md).

```
git clone https://github.com/kshitijg92/deephaul && cd deephaul
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
```

## Play a game with the scripted bot

```
python pilot/run_pilot.py expert acceptance 5454311876857534423 fog out/demo --rules dh-0.3
```

This plays one full game of the built-in scripted bot (`expert`, configuration `acceptance`) on Round 2 map 3, with
the map hidden (`fog`; `full` shows the whole map) under the published rules (`dh-0.3`). It takes about ten seconds and
prints the game's summary row, which is the same on every machine: it arrives with a Haul of 6000 after 2730 ticks
and 258 calls. The folder `out/demo` gets the summary row (`summary.jsonl`) and the call-by-call log
(`*.calls.jsonl`). The 16 Round 2 seeds are in [`results/round2/seeds.txt`](results/round2/seeds.txt), and the bot's
result on each of them is in `results/round2/bot_results.csv`.

## Run a model through the harness

The same command plays a model. The first argument picks the backend, the second the model:

```
python pilot/run_pilot.py BACKEND MODEL SEED fog OUTDIR --rules dh-0.3 [--think EFFORT] [--hint pilot/hints/clock1.txt]
```

| Backend | Plays | Needs |
|---|---|---|
| `ollama` | a local model served by Ollama (`/api/chat`) | Ollama running; `OLLAMA_URL` overrides the default `http://127.0.0.1:11434/api/chat` |
| `llamacpp` | a local model served by llama.cpp's server | the server running |
| `claude`, `codex` | a model through the Claude Code or Codex command-line tool | the tool installed and logged in; each call runs it in an empty folder with a copy of the login and every tool disabled |
| `anthropic_api`, `openai_api`, `openrouter_api`, `perplexity_api` | a model through the vendor API | `pip install -e ".[bench]"` and a key (below) |

**Offline check, no model and no keys.** `scripts/ollama_stub.py` answers like an Ollama server with a short fixed
sequence of replies, so the whole harness (prompt, reply parsing, engine, logs) runs without a model:

```
python scripts/ollama_stub.py &                          # listens on 127.0.0.1:11435
OLLAMA_URL=http://127.0.0.1:11435/api/chat \
  python pilot/run_pilot.py ollama stub 5454311876857534423 fog out/stub --rules dh-0.3 --probes 0
kill %1
```

The stub's game ends after six calls: three moves, a purchase and an item use that the game rejects (the rig is not
at the base and holds no recall), then `end_run`, so the summary row says `abandoned`. The summary row and the call
log are written as for a real model.

**API keys.** The API backends read their keys from a file, never from the standard variable names: by default
`.secrets/api.env` in the checkout, or the file named by `DH_API_KEYS`. The file holds lines such as
`DH_OPENAI_API_KEY=...` (also `DH_ANTHROPIC_API_KEY`, `DH_OPENROUTER_API_KEY`, `DH_PERPLEXITY_API_KEY`). Every
call's estimated cost is appended to a ledger; `DH_API_CAP_<PROVIDER>` (in dollars) stops a game when the ledger
reaches it.

The published games used `--rules dh-0.3` and `fog`, with `--think` set to the effort shown in the table. Always
pass `--rules dh-0.3`: without it, `run_pilot.py` uses `dh-0.2.1`, the pilot's prompt on the current engine (not the
engine at tag `dh-0.2.1`). Model replies are not deterministic, so a new game will not repeat a logged one.

## Reproduce the published numbers

The call-by-call logs of the games behind the results are in the dataset
[`kshgupta1/deephaul-logs`](https://huggingface.co/datasets/kshgupta1/deephaul-logs) on Hugging Face (CC BY 4.0).
With a copy of the dataset in `DATA`:

```
python pilot/rescore.py --data DATA          # recomputes the leaderboard and compares every value
```

It ends with `MATCH: 70 model setups and 2 bot rows, 1563 games; every value is identical to
results/published_table.json`. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) covers the rest: the score's denominator,
the results packet, the charts, the readout scripts, replays, and the Round 2 seed check
(`python results/round2/verify_commitment.py`), with what each one reproduces and what it cannot.

## What is where

| Path | Contents |
|---|---|
| `deephaul/` | The package: engine (`core/`), game server, harness, search planners, baselines, tools |
| `docs/` | How to play, the rules, the specification and its errata, the API, install and reproduce guides |
| `pilot/` | The harness that played the models (`run_pilot.py`), API backends, hint files, and the table, chart and readout scripts |
| `results/` | The leaderboard, the published table, the results packet, the charts, the Round 2 seeds and commitment |
| `scripts/` | Rules-release tools, the website export, the packet check, the Ollama stub |
| `spec_checks/` | Checks of the specification's numbers |
| `tests/` | Tests by module |

## Tests

```
pytest
```

The full suite takes 15 to 25 minutes. Run it from a git checkout (some server tests read the current commit); a
few tests start local server processes and sandboxes (bubblewrap). On a fresh install it ends with no failures and
no errors: 1,885 passed, 20 skipped, 432 expected failures.

- **394 expected failures are tests of the earlier dh-0.2.1 rules.** They pin values of those rules (rule
  constants, golden files, recorded fixtures, hashes), and the engine implements dh-0.3. They are listed in
  [`tests/legacy_dh021.txt`](tests/legacy_dh021.txt) (393 tests, plus `tests/P2/test_p2_check1.py`, which fails
  at import and is reported as one item) and marked by [`tests/conftest.py`](tests/conftest.py). They still run.
  At the tag `dh-0.2.1` they pass, except
  `tests/B2/test_expert_static.py::test_t42_manifest_declares_every_constant`, which there also needs the B2 issue
  log; that log is not in this repository.
- **38 expected failures** are marked in `tests/integration/test_import_graph.py` itself: imports between modules
  that the import contract does not declare.
- **20 skips:** 17 tests need the harness-spike records, which are not in this repository (point
  `DH_HARNESS_SPIKE` at them); one parameter set is empty; and two long runs start only on request:
  `pytest -m b2_sweep` (the scripted bot's 192-episode server sweep) and `pytest -m slow` (1,000 mutated game logs).

## How AI tools were used

Most of the code, tests and documentation in this repository were written by AI coding agents. Codex agents built
most of the engine and the baselines; Claude agents coordinated the work, wrote the model harness and the analysis
scripts, and built the second search planner and the scripted bot, so that components that check each other come
from different model families. A person set the goals, played the game and reviewed the results.

## License and citation

The code is under the MIT license ([`LICENSE`](LICENSE)). The results, charts and game logs are under CC BY 4.0
([`LICENSE-docs`](LICENSE-docs)). To cite DeepHaul, use [`CITATION.cff`](CITATION.cff).
