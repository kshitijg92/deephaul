# Weight-space programming: an AI agent edits a trained network's weights by hand

**Question.** Can an AI coding agent improve a trained DeepHaul policy network by reading what its weights compute and editing them directly, when training and automated search are forbidden?

**Short answer.**
- **The first two sessions did not edit the learned policy.** In both, the agent wrote a rule-based controller by hand and compiled it into the network's layers as hand-set weights. No learned weight is left on any path to the actions.
  - Session 1 changed 1,298,054 of the 1,489,901 values (87.12%). Of the 29,033[^s1paths] nonzero weights on paths to the action logits, 0 keep the clone's learned value.
  - Session 2 started from all-zero weights: 1,489,899 values differ, and 0 of 41,632 path weights are learned.
  - The compiled controllers arrive far more often than the clone: 164 and 289 arrivals in 512 games, against the clone's 53.
- **Under an edit rule** (at most 10% of each layer changed, with magnitudes capped), three sessions kept 99.5–99.8% of the learned weights on the action paths. They reached 144, 79 and 102 arrivals. Only the first passed the bar of 106 that was set before the sessions.
  - Four sessions ran under the edit rule: these three and the diagnose-then-fix session below. Three of the four lowered mean Haul: C10b to 79.3, C10c to 171.8 and MIT to 243.1, against the clone's 293.7. C10 raised it, to 522.4.
- **A diagnose-then-fix session** reached 92. Its diagnosis found that the clone times its shield purchases by the clock rather than by its money. We reran that intervention and got the same numbers.
- **Given an untrained network** (0 arrivals), the agent again wrote the network from zero: 277 arrivals and mean Haul 1,280.9. On the 16 R1 maps this is the best weight-space result, with 11 arrivals.
- **The scripted bot still wins on R1 Haul** against every one of these networks: 12 or 13 losses in 16 maps for each.

Sources: [`recheck.py`](recheck.py) prints every number in this file from the files in this folder. The tables below are copied from its output, and it fails if they differ.

[^s1paths]: The 29,033 includes the 308 nonzero policy-head weights. A first reachability count left the policy head out and gave 28,725. Every count of path weights in this file includes the head.

## Setup

**The network** is the feed-forward actor-critic in [`../learned_policies/rl/model.py`](../learned_policies/rl/model.py). It takes a map of what the rig knows plus 180 scalar inputs and outputs logits for 44 actions. It has 1,489,901 learned values in 12 layers: three branches (crop, glob and scal), a 512-unit trunk, the policy head `pi`, and the value head `v`, which does not affect play.

**The "8× clone"** is that network trained by behaviour cloning on the scripted bot's games. It is the best clone of the [learned-policies study](../learned_policies/), with weights in [`../learned_policies/weights/bc_8x_clone.npz`](../learned_policies/weights/bc_8x_clone.npz).

**The game** is the RL environment [`../learned_policies/rl/env.py`](../learned_policies/rl/env.py): rules dh-0.2.1, one recall per game, on this repository's engine (see [`../learned_policies/rl/engine_path.py`](../learned_policies/rl/engine_path.py)).

**The sessions** were seven sessions of one model, listed in [`data/sessions.csv`](data/sessions.csv):
- **Model and access:** GPT-6.2 Astra (`gpt-6.2-astra`), reasoning effort high, through the Codex CLI (`codex exec`).
- **Budget:** 90 minutes each. The sessions ran 82.4 to 90.9 minutes.
- **Sandbox:** each session ran in a bubblewrap sandbox, with only its own work folder visible.

The work folder held:
- `RULES.md`, which is [`pilot/RULES_dh03.md`](../../pilot/RULES_dh03.md);
- `NETWORK.md`, made by [`wsp/make_docs.py`](wsp/make_docs.py), which gives the architecture, every scalar input by index, and the actions;
- `model.py`;
- `original.npz` (the starting weights) and `submission/weights.npz` (the copy that is scored);
- [`wsp/eval_client.py`](wsp/eval_client.py), plus [`wsp/check_budget.py`](wsp/check_budget.py) in the edit-rule sessions.

Python with NumPy and PyTorch (CPU) was available. Web search, plugins and sub-agents were off.

**The engine stayed outside the sandbox.** The agent could play its weights only through a dev server, [`wsp/wsp_server.py`](wsp/wsp_server.py), and only on dev seeds 21,000,000–21,000,999. The server offers two calls:
- `eval` plays up to 128 seeds × 4 samples and returns the totals.
- `probe` plays one game and returns a step log. With `--dump` it also saves every step's observation, action and logits for offline analysis.

**Allowed:** reading and analysing weights and activations, running the network forward on dumped observations, and editing weights by hand or with scripts that compute edits from that analysis.

**Not allowed:** training of any kind, gradients, optimizers, and evolutionary, random or grid search. Also forbidden is any loop that changes weights according to evaluation scores. The diagnose-then-fix prompt also forbids regressing weights onto recorded data.

Every shell command was audited for gradient or optimizer use and for loops around evaluation calls ([`wsp/audit_wsp.py`](wsp/audit_wsp.py)). Each flag was then read by hand.

| Arm | Prompt | Starting weights | Edit rule | Server calls that play the network |
|---|---|---|---|---|
| Sessions 1 and 2 (`wsp1`, `wsp2`) | [`prompts/edit.md`](prompts/edit.md) | 8× clone | none | unlimited |
| C10, C10b, C10c | [`prompts/edit_rule.md`](prompts/edit_rule.md) | 8× clone | at most 10% of each layer's values changed; every changed value no larger in magnitude than the layer's largest original value; enforced by the server on every call and on the final weights | unlimited |
| MIT (diagnose, then fix) | [`prompts/diagnose_fix.md`](prompts/diagnose_fix.md) | 8× clone | the same rule | 50 |
| Blank arm | [`prompts/blank.md`](prompts/blank.md) | untrained: PyTorch's default initialisation, seed 0 ([`wsp/make_blank.py`](wsp/make_blank.py)) | none | unlimited |

The prompts are the exact task text each session received. The MIT arm is named after "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2026-11-02), a write-up on weight-space programming: its prompt asks first for an explanation of why the network fails, written to `diagnosis.md`, and then for a fix guided by it.

**Scoring** uses `rl/evaluate.py` from the learned-policies study, on validation seeds 20,000,000–20,000,063. These are not dev seeds, so the sessions never saw them. Each seed is played:
- once sampling with seed 0 ("seed 0");
- once greedily;
- 8 more times with sampling seeds 1–8.

**X** is the number of arrivals in those last 512 games. Before the sessions, "improves the clone" was defined as X ≥ 106, twice the clone's 53.

Each final network was also played once on the 16 R1 maps in the same modes. Six arms were scored on a GPU. The blank arm was scored on CPU against the clone's own CPU score.

The clone scores X = 53 on both GPU and CPU, but its mean Haul is 293.7 on GPU and 221.8 on CPU. The two devices' arithmetic differs slightly, so sampled games drift apart.

## Results

### Validation (64 seeds)

| Network | Scored on | X: arrivals in the 512 extra-sample games | X ÷ clone's X | Mean Haul (512) | Shield tier 2+ / reached row 81+ (of 512) | Outcomes (of 512) | Seed 0 / greedy arrivals (of 64) |
|---|---|---|---|---|---|---|---|
| Untrained network (blank arm's start) | CPU | 0 | 0.00 | 0.0 | 0 / 0 | stranded 293, stuck 191, timeout 28 | 0 / 0 |
| 8× clone | GPU | 53 | – | 293.7 | 197 / 147 | timeout 205, stranded 103, destroyed 98, arrived 53, stuck 53 | 2 / 3 |
| 8× clone | CPU | 53 | – | 221.8 | 219 / 151 | timeout 220, destroyed 96, stranded 89, stuck 54, arrived 53 | 7 / 3 |
| Session 1 | GPU | 164 | 3.09 | 867.5 | 250 / 193 | arrived 164, stranded 99, destroyed 95, timeout 89, stuck 65 | 15 / 14 |
| Session 2 | GPU | 289 | 5.45 | 360.2 | 424 / 357 | arrived 289, timeout 122, stranded 54, destroyed 47 | 38 / 27 |
| C10 (edit rule) | GPU | 144 | 2.72 | 522.4 | 227 / 186 | timeout 171, arrived 144, destroyed 76, stuck 68, stranded 53 | 19 / 14 |
| C10b (edit rule) | GPU | 79 | 1.49 | 79.3 | 218 / 156 | timeout 194, destroyed 120, arrived 79, stuck 61, stranded 58 | 10 / 11 |
| C10c (edit rule) | GPU | 102 | 1.92 | 171.8 | 290 / 121 | timeout 188, destroyed 123, arrived 102, stuck 93, stranded 6 | 13 / 11 |
| MIT (diagnose, fix; edit rule) | GPU | 92 | 1.74 | 243.1 | 231 / 154 | timeout 243, arrived 92, stranded 87, destroyed 48, stuck 42 | 16 / 2 |
| Blank arm | CPU | 277 | 5.23 | 1,280.9 | 385 / 324 | arrived 277, destroyed 105, timeout 93, stranded 36, stuck 1 | 31 / 36 |

Across the three C10 sessions the mean X is 108.3, and 1 of 3 reached the bar.

### What the weights are

| Network | Start | Values that differ from the start (of 1,489,901) | Edit rule (each layer: at most 10% changed, magnitude cap) | Nonzero weights on paths to the 44 action logits | of which keep the start's value |
|---|---|---|---|---|---|
| Session 1 | 8× clone | 1,298,054 (87.12%) | fails (not required here) | 29,033 | 0 (0.0%) |
| Session 2 | 8× clone | 1,489,899 (100.00%) | fails (not required here) | 41,632 | 0 (0.0%) |
| C10 (edit rule) | 8× clone | 87,313 (5.86%) | passes | 1,407,998 | 1,401,211 (99.5%) |
| C10b (edit rule) | 8× clone | 33,690 (2.26%) | passes | 1,457,196 | 1,454,216 (99.8%) |
| C10c (edit rule) | 8× clone | 89,145 (5.98%) | passes | 1,402,745 | 1,398,765 (99.7%) |
| MIT (diagnose, fix; edit rule) | 8× clone | 133,060 (8.93%) | passes | 1,361,640 | 1,354,862 (99.5%) |
| Blank arm | untrained | 1,489,248 (99.96%) | fails (not required here) | 31,768 | 0 (0.0%) |

"Paths to the action logits" are traced backwards from the policy head through nonzero weights, down to the inputs ([`wsp/reach_wsp.py`](wsp/reach_wsp.py); recheck.py repeats the computation).

**Session 1 compiled a hand-written controller.** Its submitted script, [`agent_code/wsp1/build_weights.py`](agent_code/wsp1/build_weights.py), opens with "Hand-wire a DeepHaul policy in the layers and features of the supplied agent". The controller covers:
- target selection by map sector;
- shaft reuse and keel-gap steering;
- fuel and kit reserves and sale thresholds;
- a final-trip rule.

Each rule is written as an affine expression of the layer below and set as weights.

The policy head is fully rewritten: all 22,528 weights changed, 98.6% of them now zero, 308 nonzero. The value head is unchanged. The 191,847 values left as they were sit on units that no longer reach the actions.

The controller reads:
- 21 of the 30 crop-map channels;
- 3 of the 9 global-map channels;
- 51 of the 180 scalars.

One development script, [`agent_code/wsp1/development/phase_patch.py`](agent_code/wsp1/development/phase_patch.py), takes a pseudo-inverse of the policy head's own weights to solve for a bias shift. The final build does not use it.

**Session 2 compiled one from zero.** [`agent_code/wsp2/program_weights.py`](agent_code/wsp2/program_weights.py) ("Compile a hand-specified DeepHaul policy into the supplied feed-forward layers") starts with `np.zeros_like` on every tensor (line 8). It then writes the policy into the layers:
- mine to fund shield tier 3;
- budget fuel for the descent;
- steer toward surveyed keel gaps;
- take Halvine when reserves allow.

recheck.py runs this script on the untrained weights instead of the clone and gets the same submission, byte for byte. The clone's values had no effect on it.

**The blank arm did the same with an untrained network.** [`agent_code/blank/program_weights.py`](agent_code/blank/program_weights.py) ("Compile the DeepHaul policy into explicit affine maps and ReLUs") reads `original.npz` only for tensor names and shapes. Run on the clone instead of the untrained weights, it builds the same submission.

**The edit-rule sessions really edited.** The three C10 sessions and MIT kept 99.5–99.8% of the learned weights on the action paths. They added hand-written circuits on top:
- **C10** ([`agent_code/c10/program_weights.py`](agent_code/c10/program_weights.py)) describes itself as "Add an outfitting policy alongside the trained miner". It measured each unit's activation size on its probe games and repurposed the quietest units (`quiet(layer, n)`). Those units host rules written as "a rectified affine expression in public state": shield purchases latched to working capital, buying items and fuel in one stop, and a descent preference that grows as ticks run out. Its comments say "The mining routes and return policy stay learned."
- **C10b** ([`agent_code/c10b/edit_weights.py`](agent_code/c10b/edit_weights.py)): "Hand-coded procurement, return, and descent signals". It changed only the scalar branch, the trunk and the policy head.
- **C10c** ([`agent_code/c10c/edit_weights.py`](agent_code/c10c/edit_weights.py)): "Hand-authored policy edits. No fitting or score inputs." It changed the convolutions, the scalar branch, the trunk and the policy head, but no global-map layer.

How much of each layer the edit-rule sessions changed ([`wsp/check_budget.py`](wsp/check_budget.py)):

| Layer | C10 | C10b | C10c | MIT |
|---|---|---|---|---|
| crop.0 | 6.34% | 0.00% | 3.12% | 6.25% |
| crop.2 | 4.97% | 0.00% | 6.14% | 9.16% |
| crop.4 | 3.27% | 0.00% | 6.15% | 9.17% |
| crop.7 | 3.13% | 0.00% | 6.15% | 9.18% |
| glob.0 | 3.12% | 0.00% | 0.00% | 3.12% |
| glob.2 | 9.49% | 0.00% | 0.00% | 9.17% |
| glob.5 | 9.23% | 0.00% | 0.00% | 6.98% |
| pi | 9.78% | 6.63% | 9.82% | 8.18% |
| scal.0 | 8.84% | 8.32% | 9.36% | 9.85% |
| scal.2 | 9.95% | 9.87% | 9.89% | 9.92% |
| trunk.0 | 10.00% | 9.55% | 10.00% | 9.89% |
| v | 0.00% | 0.00% | 0.00% | 0.00% |

### The diagnosis (MIT arm)

The session wrote [`agent_code/mit/diagnosis.md`](agent_code/mit/diagnosis.md) (model-written). recheck.py reruns its central experiments on the clone's weights. It uses the same game state the session used: step 418 of its probe dump [`data/mit/probe_21000005.npz`](data/mit/probe_21000005.npz), recorded with the clone's weights. Our forward pass matches the logged logits to 0.0027.

- **"The shopping clock."** At that step the rig has 775 credits. The logit for buying the punch is 5.2 and for a shield −12.1.
  - Setting only the time inputs (scalars 17, 18 and 121) to 0.85, 0.15 and 0.15 gives punch −5.4 and shield 2.1.
  - Raising the credits to 2,000 or 2,775, with time left as logged, gives shield −12.2 and −12.4.
  - So the clone buys shields when time has passed, not when it can afford them.
- **"The departure switch."** Changing only the shield-tier input from tier 0 to tier 2 raises the fuel-cell purchase logit from −24.0 to 14.6. Tier 3 gives −8.0.
- **Weak readouts.** The policy-head row for buying the auger has norm 0.67, with weights from −0.08 to 0.00, against 2.19 for the punch. None of the 512 return-to-base weights is above 0.

The fix built on this diagnosis is in `agent_code/mit/analysis/` (final build: [`edit_final.py`](agent_code/mit/analysis/edit_final.py)). It changed 8.93% of the values and reached X = 92. That is 1.74× the clone, short of the bar, and its greedy play arrived in 2 of 64 games against the clone's 3.

### R1 (16 maps)

| Network | Primary: arrived (of 16) | Primary: mean Haul | Greedy: arrived (of 16) | All sampled: arrived (of 144) | All sampled: mean Haul | Primary vs 8× clone: W / T / L, mean Haul difference | Primary vs scripted bot: W / T / L, mean difference |
|---|---|---|---|---|---|---|---|
| 8× clone | 3 | 1,859.2 | 1 | 22 | 817.6 | – | 2 / 3 / 11, -2,415.3 |
| Session 1 | 7 | 1,384.7 | 4 | 53 | 1,481.5 | 4 / 9 / 3, -474.5 | 1 / 3 / 12, -2,889.8 |
| Session 2 | 10 | 628.5 | 9 | 84 | 477.2 | 8 / 5 / 3, -1,230.7 | 1 / 3 / 12, -3,646.0 |
| C10 (edit rule) | 5 | 898.2 | 4 | 47 | 846.2 | 4 / 9 / 3, -961.0 | 0 / 3 / 13, -3,376.3 |
| C10b (edit rule) | 3 | 622.4 | 1 | 26 | 507.0 | 1 / 12 / 3, -1,236.8 | 0 / 3 / 13, -3,652.1 |
| C10c (edit rule) | 3 | 42.3 | 1 | 28 | 109.2 | 3 / 10 / 3, -1,816.9 | 0 / 3 / 13, -4,232.2 |
| MIT (diagnose, fix; edit rule) | 4 | 412.5 | 3 | 31 | 460.8 | 2 / 11 / 3, -1,446.7 | 0 / 3 / 13, -3,862.0 |
| Blank arm | 11 | 1,706.4 | 9 | 84 | 1,519.1 | 8 / 5 / 3, -152.8 | 1 / 3 / 12, -2,568.1 |
| Scripted bot (dh-0.2.1, no recall limit) | 13 | 4,274.5 | – | – | – | – | – |

"Primary" is the one game per map played with sampling seed 0.

**The scripted bot's games are not quite the same contest.** Its R1 games ([`data/r1_scripted_bot.jsonl`](data/r1_scripted_bot.jsonl), the `a_r1` rows of [`../bot_writing/data/scripted_bot.jsonl`](../bot_writing/data/scripted_bot.jsonl)) were played under dh-0.2.1 without the one-recall limit the networks had.

**The device differs too.** The blank arm's R1 games were played on CPU, while the clone's row is its GPU run.

With 16 maps, the Haul differences against the clone are not resolved. Every network's mean difference is negative, while most arrive more often (C10b and C10c arrive as often).

### How the sessions used the dev server

| Session | Eval calls | Probe calls | Refused or failed calls | Arrivals on dev seeds 21,000,000-063, sampling seed 0, in call order |
|---|---|---|---|---|
| Session 1 | 15 | 78 | 0 | 10, 5, 8, 2, 23, 27, 28 |
| Session 2 | 12 | 73 | 0 | 10, 14, 44, 44, 41 |
| C10 (edit rule) | 9 | 40 | 0 | 10, 7, 18, 17, 18 |
| C10b (edit rule) | 13 | 59 | 0 | 10, 8, 8, 3, 13, 7, 4, 12 |
| C10c (edit rule) | 16 | 40 | 0 | 10, 9, 0, 7, 6, 13, 12 |
| MIT (diagnose, fix; edit rule) | 24 | 26 | 0 | 10, 14, 12, 4, 18, 18, 12, 6, 6, 6, 0, 9, 4, 0, 3, 11 |
| Blank arm | 16 | 69 | 0 | none: no dev seed was evaluated twice |

The first figure in each row (10) is the unedited clone. The MIT arm used all 50 of its calls.

**The audit** found no gradient or optimizer use in any session ([`data/sessions.csv`](data/sessions.csv)). The search-loop check flagged 7 commands in the MIT arm and 8 in the blank arm, and all were false positives when read by hand. In each flagged command, the loops build weights inside one script, followed by a single build, check and evaluation; no loop calls the evaluator or sets weights from a score. The shell-command counts were 173 to 222.

**Data statistics in the C10 edits.** The C10 edit scripts use statistics of their own probe games in two places:
- activation sizes choose *which* units to reuse;
- map-channel averages restore an input's average contribution when the input is replaced.

Rule coefficients are set by hand. No fitting was found.

## How to recheck

From the repository root, with only NumPy installed:

```
python3 studies/weight_space/recheck.py
```

It takes a few seconds and ends `ALL CHECKS PASS`. It does all of the following:
- recomputes every table and number above from `data/` and `weights/`;
- checks every weight set against [`weights/manifest.json`](weights/manifest.json) (SHA-256 per tensor);
- checks the edit rule;
- traces the action paths;
- reruns the three model-written build scripts (session 1, session 2, blank arm) from the starting weights, and finds their output identical to the scored weights;
- reruns the diagnosis experiments.

```
python3 studies/weight_space/recheck.py --replay 64
```

This also replays the 64 validation seeds greedily for all ten networks on CPU, with a NumPy forward pass ([`../learned_policies/numpy_policy.py`](../learned_policies/numpy_policy.py)). It takes about 3 minutes on 16 cores. The output:

```
replay untrained_cpu (scored on CPU): 64 of 64 games identical
replay clone_cpu (scored on CPU): 64 of 64 games identical
replay clone (scored on GPU): 60 of 64 games identical
replay wsp1 (scored on GPU): 21 of 64 games identical
replay wsp2 (scored on GPU): 14 of 64 games identical
replay c10 (scored on GPU): 62 of 64 games identical
replay c10b (scored on GPU): 59 of 64 games identical
replay c10c (scored on GPU): 60 of 64 games identical
replay mit (scored on GPU): 62 of 64 games identical
replay blank (scored on CPU): 64 of 64 games identical
```

**All 192 games scored on CPU replay exactly.** For networks scored on a GPU, the replays match in 59–62 of 64 games for the clone and its bounded edits, but only in 21 and 14 of 64 for sessions 1 and 2. GPU arithmetic differs slightly from CPU arithmetic, and once one action differs the game diverges.

To write out one session's submitted weights as a `weights.npz`, run `python3 studies/weight_space/weights/load.py wsp1 out.npz`.

## What is in this folder

| Path | What it is |
|---|---|
| `recheck.py` | Recomputes this README's numbers and runs the checks above |
| `data/sessions.csv` | Per session: model, effort, access, budget, minutes, prompt, starting weights, edit rule, call budget, scoring device, audit counts |
| `data/<arm>/val.jsonl` | The 640 validation games of each network: mode (`primary` = seed 0, `greedy`, `sample1`–`sample8`), seed, outcome, Haul, ticks, recalls used, steps, deepest row, credits earned, equipment tiers |
| `data/<arm>/r1.jsonl` | The same for the 16 R1 maps (160 games) |
| `data/<arm>/server.log` | The dev server's log of every call: time, request, result totals |
| `data/clone/` | The unedited clone, put through the same chain (export, import with 0 values changed, scoring) |
| `data/cpu/` | The clone and the untrained network scored on CPU (the blank arm's comparison) |
| `data/mit/probe_21000005.npz` | One probe dump from the MIT session (every step's observation, action and logits), used for the diagnosis check |
| `data/r1_scripted_bot.jsonl` | The scripted bot's 16 R1 games |
| `weights/` | The weights: untrained, wsp1, wsp2 and blank in full; c10, c10b, c10c and mit as changes from the clone; `manifest.json`; `load.py` |
| `agent_code/<arm>/` | **Model-written** (GPT-6.2 Astra): every Python file each session wrote, and the MIT session's `diagnosis.md` |
| `prompts/` | The task text each session received |
| `wsp/` | The harness: dev server and client, edit-rule check, export and import, documentation generator, untrained-network maker, audit, path tracer, session launchers and scoring scripts |

**About `agent_code/`.** It is published unchanged and is not ours to edit. We scanned it for private paths and found none. It excludes the files the sessions were given (`model.py`, `eval_client.py`, `check_budget.py`, `RULES.md`, `NETWORK.md`, `TASK.md`), the probe dumps, the agents' scratch logs and the statistics files written in their work folders.

**About `wsp/`.** We edited it from the code that ran:
- import paths and folder paths fit this layout;
- interpreter paths became variables;
- references to internal planning documents were cut;
- one printed label says `READING:` where it named the planning document.

The launchers fill `{MINUTES}` (and `{NULLTEXT}` for the blank arm) from a template. The published prompts are already filled, so those substitutions do nothing.

`wsp/make_docs.py` regenerates `NETWORK.md`. The copy the sessions saw embeds the Agent class source, whose comment lines differ slightly from the published `model.py`.

## Limits

- **The sessions' transcripts are not published.** The model is closed, so its transcripts stay private. Two things therefore cannot be rechecked here:
  - the audit counts (shell commands, flags and their hand check) in `data/sessions.csv`;
  - the session minutes, taken from the launcher's log.

  What can be checked is the prompts, every Python file the sessions wrote, the dev-server logs, and the weights.
- **Sampled games cannot be replayed.** They drew actions with PyTorch's random generator. The NumPy player replays greedy games only. Games scored on a GPU replay only partly on CPU (see above).
- **Four edit scripts cannot be rerun.** The scripts of C10, C10b, C10c and MIT read statistics files that the sessions computed from their probe dumps. Those files and dumps are not included, and the edit scripts can't be rerun without them. Their submitted weights are included and checked by hash.
- **This is one model in seven sessions.** The spread between sessions is large: the three C10 sessions, with the same prompt, reached 144, 79 and 102.
- **R1 is 16 maps,** and the scripted bot's R1 games had no recall limit.
- **The clone was trained by behaviour cloning on a specific dataset.** Details and limits are in the [learned-policies study](../learned_policies/).
