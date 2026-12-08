# Models writing bots

On the leaderboard a model plays move by move. Here a model instead writes a bot, a Python program, in one offline
session, and the bot is then scored on the Round 2 maps like any other player. The question is how good a bot each
model writes, compared with the scripted bot and with the same model playing live.

27 bots from 7 models are scored: 25 written in Claude Code or the Codex CLI, and 2 written by DeepSeek V4.1 Flash in
this study's own harness. All numbers below are recomputed by [`recheck.py`](recheck.py) from the files in
[`data/`](data).

## Setup

**The session.** One model works alone in a bubblewrap sandbox for a fixed time. Its `/work` folder holds:

- the task text, [`harness/cli/task_template.md`](harness/cli/task_template.md) with `{MINUTES}` filled in, given as
  the only prompt;
- the rules of the time, rules version dh-0.2.1 (byte-identical to [`pilot/RULES_pilot.md`](../../pilot/RULES_pilot.md));
- the controller API (byte-identical to [`docs/API.md`](../../docs/API.md)) and the bot library
  [`bots/dh_api/`](bots/dh_api);
- a weak starter bot, [`bots/starter/policy.py`](bots/starter/policy.py), which never reaches the depot;
- `devplay.py`, which plays the bot on dev maps 9500–9599 through a dev server outside the sandbox. No other map
  was served; the evaluation maps were never in reach.

The repository was not mounted. The session ends when the model replies without a tool call or when its time is up;
whatever is then in `submission/` is the bot.

**Models, effort and access.**

| Models | Access | Effort | Tools |
|---|---|---|---|
| Claude Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5 | Claude Code CLI | high | Bash, Read, Write, Edit, Glob, Grep; at most 300 turns |
| GPT-6.2 Astra, GPT-6.2 Sol | Codex CLI | high | the CLI's shell and file tools and its built-in clock tool; web search, plugins and sub-agents off |
| DeepSeek V4.1 Flash (`perplexity/deepseek-v4.1-flash`) | Perplexity API, through this study's harness ([`harness/api/`](harness/api)) | `reasoning_effort` high | `bash`, `read_file`, `write_file`, `edit_file` and a clock tool |

- **Budget.** 60 minutes, except `codex_astra_20m` (20) and `opus55_high_b` (45). `opus55_high_b` starts from the bot
  of an earlier session with the note [`harness/cli/continue.md`](harness/cli/continue.md); every other session starts
  from the starter bot.
- **Clock conditions.** "No clock": nothing about time beyond the task text. "Deadline line": one line giving the end
  time, and `date` works. "Clock tool only": a tool that returns the current UTC time ("Return the current time in
  UTC."), with the task text unchanged. "12 time nudges": when the model stopped early it was told the time left, up to
  12 times. The Codex CLI has a clock tool built in. `date` worked in every session.
- **The CLI sandboxes** (launchers in [`harness/cli/`](harness/cli)) had network access, which the CLIs need; the task
  forbids using it. The CLI is killed 10 minutes after the budget.
- **The API harness** for DeepSeek has no network in the sandbox. Each command has 120 seconds, and old tool outputs
  are elided from the context above 60,000 prompt tokens. The budget is in session time, which stands still while the
  API makes the harness wait on its rate limit. Its clock tool showed session time, while `date` showed real time. In
  the two scored sessions, 60 minutes of session time took 75.5 and 199.7 real minutes, with 21 and 106 such waits
  ([`data/sessions.csv`](data/sessions.csv)).
- **Sessions that are not scored** are listed in [`data/unscored_sessions.csv`](data/unscored_sessions.csv). A session
  that ended early for a reason outside the model was not scored and was run once more: `codex_sol_b` stopped when the
  host's disk filled and was run again as `codex_sol_b_r`. Of the DeepSeek sessions, `_a` and `_b` ended when the API's
  rate limit stalled them for more than 10 minutes, and `_d` when the host's disk filled; `_c` and `_e` ran to the time
  limit and are scored.
- **One scored session ended early.** `sonnet55_clock_b` stopped at 44.4 of its 60 minutes on an external API error
  (the `note` column of [`data/sessions.csv`](data/sessions.csv)). It was not run again, and its bot is scored as it
  stood.
- **GLM 5.3 Flash was not completed.** Three sessions were started in the same harness. Two ended on the API's rate
  limit, and the third passed the harness's 4-hour real-time ceiling before its 60 minutes of session time were up. No
  GLM bot is scored.

**Scoring.** [`score/play_bot.py`](score/play_bot.py) plays one bot on a list of maps; [`score/score_bots.py`](score/score_bots.py)
runs all the modes for a list of sessions.

- **Round 2 (the main score).** Rules dh-0.3, the 16 Round 2 maps, fog, one game per map. The score is Haul ÷
  UB_market, mean ± one standard error over the 16 maps, the scale of the leaderboard. A game that does not reach the
  depot scores 0. A second run gives the same 448 of 448 games (27 bots and the starter), so one game per map is the
  bot's score. Not every bot is deterministic, though:
  - `opus55_ctrl_a` calls `random.choice` without a seed ([`bots/opus55_ctrl_a/policy.py`](bots/opus55_ctrl_a/policy.py),
    line 244). Its scored games repeat.
  - In the `b_oldapi` mode, without the adapter, its games varied from run to run in calls and ticks, with the same
    outcome and Haul.
  - Only one run of that mode is included here, so the variation cannot be rechecked.
- **R1 under dh-0.2.1.** The 16 Round 1 maps under the rules the bots were written for, scored by the original bot
  scorer [`pilot/eval_controller.py`](../../pilot/eval_controller.py). It is shown as mean Haul.
- **How a bot runs.** Each bot runs in the harness's `PolicySandbox`: its own process, no network, no files beyond its
  bundle, 2 CPU-seconds per call, and 600 CPU-seconds and 2 GiB per game. The scorer itself ran inside a second sandbox
  with no network and read-only inputs.
- **The adapter.** The bots were written for the dh-0.2.1 wire format. Under dh-0.3 the bot runner refuses them
  (`rules_version` must be `dh-0.2.1`), and the bot library rejects the new status field `recalls_used`. For the
  scores, the adapter (`--adapter legacy`) shows each bot `rules_version` dh-0.2.1 and removes `recalls_used` from
  every observation. No bot or library file is changed, and the engine still plays dh-0.3. A second adapter, with the
  dh-0.3 wire format and dh-0.3's library, gives the same 448 of 448 games (27 bots and the starter).
- **What the bots were not told.** dh-0.3 allows one recall per game. The bots were written for rules with no such
  limit and never saw it. A refused recall purchase takes no tick but uses one of the 400 calls.
- **The stall rule.** The leaderboard's game runner ([`pilot/run_pilot.py`](../../pilot/run_pilot.py)) ends a game
  after 25 calls in a row with tick and position unchanged. The game's rules and the bot scorer have no such rule, so
  the main column does not apply it. The "With stall rule" column scores each game the rule would have stopped as 0.

## Results

Round 2 is scored on dh-0.3 and R1 on dh-0.2.1. "Refused recalls" counts recall purchases refused on Round 2 because
the one recall was spent. "vs scripted bot" counts Round 2 maps won and lost against the scripted bot; ties are left
out.

| Author model | Bot | Condition | Minutes worked | Round 2: Haul ÷ UB | Arrived | With stall rule | Refused recalls | vs scripted bot (W/L) | R1, dh-0.2.1: mean Haul | Arrived |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Claude Fable 5.2 | `fable52_clock_a` | deadline line | 46.6 of 60 | 0.063 ± 0.016 | 15 | 0.063 ± 0.016 | 18 | 5 / 10 | 5,535 ± 1,910 | 13 |
| Claude Fable 5.2 | `fable52_clock_b` | deadline line | 40.9 of 60 | 0.180 ± 0.040 | 15 | 0.180 ± 0.040 | 0 | 8 / 7 | 6,855 ± 2,338 | 11 |
| Claude Fable 5.2 | `fable52_clocktool_a` | clock tool only | 46.0 of 60 | 0.086 ± 0.020 | 14 | 0.086 ± 0.020 | 16 | 7 / 8 | 8,758 ± 2,335 | 13 |
| Claude Fable 5.2 | `fable52_clocktool_b` | clock tool only | 43.5 of 60 | 0.203 ± 0.057 | 15 | 0.203 ± 0.057 | 12 | 9 / 6 | 5,624 ± 1,360 | 14 |
| Claude Fable 5.2 | `fable52_ctrl_a` | no clock, same-day control | 12.6 of 60 | 0.091 ± 0.034 | 14 | 0.091 ± 0.034 | 0 | 7 / 9 | 3,542 ± 1,037 | 13 |
| Claude Fable 5.2 | `fable52_full_a` | no clock, 12 time nudges | 54.3 of 60 | 0.186 ± 0.052 | 12 | 0.186 ± 0.052 | 34 | 6 / 9 | 7,828 ± 2,441 | 13 |
| Claude Fable 5.2 | `fable52_high_a` | no clock | 19.7 of 60 | 0.077 ± 0.033 | 10 | 0.077 ± 0.033 | 0 | 5 / 9 | 8,988 ± 3,421 | 9 |
| Claude Opus 5.5 | `opus55_clock_a` | deadline line | 41.7 of 60 | 0.032 ± 0.014 | 9 | 0.032 ± 0.014 | 0 | 4 / 11 | 2,711 ± 916 | 9 |
| Claude Opus 5.5 | `opus55_clocktool_a` | clock tool only | 33.8 of 60 | 0.116 ± 0.031 | 12 | 0.116 ± 0.031 | 0 | 7 / 8 | 3,494 ± 957 | 12 |
| Claude Opus 5.5 | `opus55_clocktool_b` | clock tool only | 43.7 of 60 | 0.083 ± 0.022 | 14 | 0.083 ± 0.022 | 0 | 9 / 6 | 4,406 ± 1,160 | 11 |
| Claude Opus 5.5 | `opus55_ctrl_a` | no clock, same-day control | 18.9 of 60 | 0.021 ± 0.004 | 15 | 0.021 ± 0.004 | 0 | 3 / 12 | 752 ± 220 | 13 |
| Claude Opus 5.5 | `opus55_high_a` | no clock | 11.4 of 60 | 0.084 ± 0.043 | 10 | 0.084 ± 0.043 | 0 | 5 / 10 | 700 ± 283 | 8 |
| Claude Opus 5.5 | `opus55_high_b` | no clock | 16.3 of 45 | 0.073 ± 0.023 | 11 | 0.073 ± 0.023 | 0 | 7 / 8 | 1,549 ± 688 | 7 |
| Claude Sonnet 5.5 | `sonnet55_clock_a` | deadline line | 41.7 of 60 | 0.082 ± 0.031 | 14 | 0.082 ± 0.031 | 0 | 5 / 10 | 2,710 ± 960 | 10 |
| Claude Sonnet 5.5 | `sonnet55_clock_b` | deadline line | 44.4 of 60 | 0.091 ± 0.021 | 13 | 0.091 ± 0.021 | 0 | 7 / 8 | 2,309 ± 854 | 11 |
| Claude Sonnet 5.5 | `sonnet55_clocktool_a` | clock tool only | 14.2 of 60 | 0.046 ± 0.015 | 12 | 0.046 ± 0.015 | 0 | 5 / 11 | 2,024 ± 706 | 13 |
| Claude Sonnet 5.5 | `sonnet55_clocktool_b` | clock tool only | 11.3 of 60 | 0.012 ± 0.010 | 5 | 0.012 ± 0.010 | 0 | 2 / 11 | 1,993 ± 884 | 8 |
| Claude Sonnet 5.5 | `sonnet55_ctrl_a` | no clock, same-day control | 14.2 of 60 | 0.004 ± 0.002 | 8 | 0.004 ± 0.002 | 0 | 3 / 11 | 203 ± 78 | 7 |
| Claude Haiku 5.5 | `haiku55_clocktool_a` | clock tool only | 12.3 of 60 | 0.002 ± 0.001 | 3 | 0.002 ± 0.001 | 0 | 0 / 12 | 12 ± 12 | 1 |
| Claude Haiku 5.5 | `haiku55_ctrl_a` | no clock, same-day control | 6.3 of 60 | 0.022 ± 0.011 | 4 | 0.022 ± 0.011 | 0 | 1 / 12 | 927 ± 322 | 6 |
| GPT-6.2 Astra | `codex_astra_20m` | built-in clock tool | 20.3 of 20 | 0.307 ± 0.051 | 15 | 0.044 ± 0.043 | 3,525 | 12 / 4 | 14,358 ± 3,667 | 12 |
| GPT-6.2 Astra | `codex_astra_a` | built-in clock tool | 60.2 of 60 | 0.162 ± 0.074 | 4 | 0.162 ± 0.074 | 3,446 | 4 / 9 | 18,571 ± 3,635 | 16 |
| GPT-6.2 Astra | `codex_astra_b` | built-in clock tool | 60.2 of 60 | 0.132 ± 0.071 | 3 | 0.132 ± 0.071 | 3,909 | 3 / 10 | 16,476 ± 3,726 | 15 |
| GPT-6.2 Sol | `codex_sol_a` | built-in clock tool | 43.0 of 60 | 0.213 ± 0.060 | 14 | 0.011 ± 0.011 | 3,128 | 10 / 6 | 15,423 ± 3,666 | 15 |
| GPT-6.2 Sol | `codex_sol_b_r` | built-in clock tool | 52.1 of 60 | 0.000 ± 0.000 | 0 | 0.000 ± 0.000 | 4,840 | 0 / 12 | 15,163 ± 3,442 | 13 |
| DeepSeek V4.1 Flash | `deepseek41f_clocktool_c` | clock tool only | 60.0 of 60 | 0.000 ± 0.000 | 0 | 0.000 ± 0.000 | 0 | 0 / 12 | 0 ± 0 | 0 |
| DeepSeek V4.1 Flash | `deepseek41f_clocktool_e` | clock tool only | 60.0 of 60 | 0.000 ± 0.000 | 0 | 0.000 ± 0.000 | 0 | 0 / 12 | 0 ± 0 | 0 |
| reference | starter bot, untouched | – | – | 0.000 ± 0.000 | 0 | 0.000 ± 0.000 | 0 | 0 / 12 | 0 ± 0 | 0 |
| reference | scripted bot | – | – | 0.114 ± 0.035 | 13 | 0.114 ± 0.035 | – | – | 4,274 ± 1,161 | 13 |

Per author model: the best bot, the mean bot (the model's bots averaged within each map, then over the 16 maps) and
the model's own leaderboard row (high effort, two games per map, from
[`results/published_table.json`](../../results/published_table.json)):

| Author model | Bots | Best bot on Round 2 | Mean bot on Round 2 | Same model playing live (Round 2) |
|---|---:|---|---:|---:|
| Claude Fable 5.2 | 7 | `fable52_clocktool_b` 0.203 ± 0.057, 15 of 16 | 0.127 ± 0.022 | 0.349 ± 0.037 (32 of 32 arrived) |
| Claude Opus 5.5 | 6 | `opus55_clocktool_a` 0.116 ± 0.031, 12 of 16 | 0.068 ± 0.012 | 0.030 ± 0.006 (31 of 32 arrived) |
| Claude Sonnet 5.5 | 5 | `sonnet55_clock_b` 0.091 ± 0.021, 13 of 16 | 0.047 ± 0.008 | 0.004 ± 0.001 (12 of 32 arrived) |
| Claude Haiku 5.5 | 2 | `haiku55_ctrl_a` 0.022 ± 0.011, 4 of 16 | 0.012 ± 0.006 | not on the leaderboard |
| GPT-6.2 Astra | 3 | `codex_astra_20m` 0.307 ± 0.051, 15 of 16 | 0.200 ± 0.061 | 0.327 ± 0.047 (31 of 32 arrived) |
| GPT-6.2 Sol | 2 | `codex_sol_a` 0.213 ± 0.060, 14 of 16 | 0.106 ± 0.030 | 0.176 ± 0.025 (31 of 32 arrived) |
| DeepSeek V4.1 Flash | 2 | `deepseek41f_clocktool_c` 0.000 ± 0.000, 0 of 16 | 0.000 ± 0.000 | 0.047 ± 0.017 (24 of 32 arrived) |

- **The best bots** on Round 2 are `codex_astra_20m` (0.307), `codex_sol_a` (0.213) and `fable52_clocktool_b`
  (0.203). 8 of the 27 bots score above the scripted bot's 0.114.
- **Bot against live play.** For Claude Opus 5.5 and Claude Sonnet 5.5, the best and the mean bot both score above the
  model's own live play. For GPT-6.2 Sol, the best bot scores above live play and the mean bot below. For Claude Fable
  5.2, GPT-6.2 Astra and DeepSeek V4.1 Flash, live play scores above every bot.
- **The DeepSeek V4.1 Flash bots scored 0.** Neither reached the depot on any Round 2 or R1 map. On Round 2 their games
  ended as `call_cap 11, destroyed 1, stranded 4` (`_c`) and `abandoned 2, destroyed 5, stranded 9` (`_e`). The same
  model playing live scores 0.047.
- **The recall rule reorders the bots.** The bots with the highest R1 Haul, `codex_astra_a` (18,571, 16 of 16 arrived)
  and `codex_astra_b` (16,476), reach the depot on 4 and 3 Round 2 maps. They keep trying to buy a second recall:
  3,446 and 3,909 refusals, and 12 and 13 of their 16 games end at the 400-call cap. `codex_sol_b_r` ends all 16 there.
- **The stall rule** would have stopped 102 bot games; 26 of them reached the depot when left to run. Applying it
  changes two scores: `codex_astra_20m` from 0.307 to 0.044 and `codex_sol_a` from 0.213 to 0.011.

## How to recheck

From the repository root, after `pip install -e ".[test]"`:

```
python studies/bot_writing/recheck.py              # every number in the tables above, from data/ (about 1 s)
python studies/bot_writing/recheck.py --replay 3   # also re-plays 3 bots on 2 Round 2 maps each (about 20 s)
```

The first command recomputes both tables and the figures in the list above, checks that every table line is in this
file, that every bot file matches the sha256 it was scored with, and that the second run and the other adapter give
the same games. `--replay N` plays the bots again with [`score/play_bot.py`](score/play_bot.py) on this repository's
engine, with the legacy adapter, and compares outcome, Haul, ticks, calls and refusals with
[`data/b_r2.jsonl`](data/b_r2.jsonl). It needs bubblewrap, like the harness's own sandbox. Its output ends with
`ALL CHECKS PASS`. Any bot can be played the same way:

```
python studies/bot_writing/score/play_bot.py studies/bot_writing/bots/codex_sol_a out/sol codex_sol_a --root . \
  --rules dh-0.3 --seeds 5454311876857534423 --api studies/bot_writing/bots/dh_api --adapter legacy --ub pilot/ub_r2.json
```

## What is in this folder

| Path | Contents |
|---|---|
| `bots/<session>/` | The 27 bots, **written by the models** and published unchanged (bytecode caches left out); the sha256 of each `policy.py` is in `data/sessions.csv` |
| `bots/dh_api/`, `bots/starter/` | The bot library the authors were given, and the starter bot |
| `data/sessions.csv` | Per session: author model, model id, effort, access, condition, budget, minutes worked, start time, sha256 of the bot |
| `data/b_r2.jsonl` | Round 2, one row per game (outcome, Haul, ticks, calls, UB, Haul ÷ UB, the call at which the stall rule would have stopped the game, refusals by reason) |
| `data/b_r2_rep2.jsonl`, `data/b_r2_native.jsonl` | Round 2 again, and with the other adapter |
| `data/a_r1.jsonl`, `data/a_pilot.jsonl` | R1 and the 4 pilot maps (9000, 9001, 9010, 9012) under dh-0.2.1, original scorer |
| `data/bridge_r1.jsonl` | R1 under dh-0.2.1 played by `play_bot.py` on the dh-0.3 engine |
| `data/b_oldapi.jsonl` | 2 Round 2 maps without the library adapter, which shows why one is needed |
| `data/scripted_bot.jsonl` | The scripted bot on the same maps |
| `data/unscored_sessions.csv`, `data/first_scoring_check.json` | Sessions not scored and why; the counts of the re-scoring check |
| `harness/cli/` | The launchers of the Claude Code and Codex sessions, the dev server and client, the clock tool, the task text |
| `harness/api/` | The harness of the DeepSeek sessions: agent loop, API client, sandbox, safe file copy |
| `score/` | The scorer |

The scripts are published as they ran, with machine paths replaced by the repository root and comments cut down. The
Claude launcher `run_author_full.sh` loses two lines. Before each time nudge, they read the rate-limit level that the
CLI reported in its session log, and stopped the nudges at 97% or more, which ended the session. They never
triggered: no session's run log records that stop. The harnesses expect
the layout of the worktree they ran in (`pilot/author/`, the dh-0.2.1 `docs/RULES.md`); they document how the
sessions were run and are not set up to run from this folder. The API harness's own test suite and mock server are not
included.

## Limits

- **Model and harness are confounded.** Claude and GPT wrote their bots inside their vendors' CLIs, with long system
  prompts and rich tools; DeepSeek wrote in this study's minimal loop, with a short system prompt, five tools, elided
  context and rate-limit waits. A difference between the two groups is a difference of model and harness together.
- **Few sessions.** One to seven sessions per model, under different clock conditions. Two sessions of the same model
  and condition can differ as much as two models do. Each bot's ± describes how it varies over the 16 maps, not how a
  second session would differ.
- **The bots were written for dh-0.2.1.** The Round 2 score answers "how does this bot do on today's benchmark", not
  "how good a bot can this model write for today's rules". The recall limit weighs most on the bots that relied on
  repeated recalls.
- **A bot's score is one game per map**, which a second run repeats; a model's live score is a two-game mean per map. Both use the
  same 16 maps and the same UB.
- **What cannot be rechecked from here.** The sessions themselves: a new session would write a different bot. The
  session transcripts of the closed models (Claude, GPT) are not published, and no hidden reasoning was read for this
  study. The DeepSeek session logs are not in the repository. "Minutes worked" was read from the session logs
  (`harness/cli/time_use.py` for the CLI sessions, the harness's `status.json` for DeepSeek). The per-call logs of the
  scoring games are not included, only one summary row per game. Re-scoring every bot with the original scorer
  gave the same 108 pilot-map and 432 R1 games as the scoring right after each session
  ([`data/first_scoring_check.json`](data/first_scoring_check.json)); those first rows are not included.
