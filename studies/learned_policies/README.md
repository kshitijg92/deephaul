# Learned policies: reinforcement learning and imitation on DeepHaul

**Question.** How far do learned neural policies get on DeepHaul? This covers policies trained by us with standard recipes, and one trained by an AI coding agent working alone in a 56.55-hour window.

**Short answer.**
- **PPO from scratch never arrived.** Two runs of 150 million steps each had 0 arrivals in every validation pass and 0 of 16 on R1. The run with an income reward learned to earn from ore above the vent layer (rows 70–81) and stayed there.
- **Behaviour cloning of the scripted bot does arrive, and more demonstrations help.** Arrivals in 512 validation games went 3 → 27 → 53 as the training games grew 324 → 1,477 → 2,956. The 8× step fell one arrival short of the doubling (54) set before the run. A network twice as wide did not help, and neither did a recurrent (GRU) network, which imitated better and played worse.
- **PPO fine-tuning from a clone erased what the clone knew.** In two runs (FT and FT2), training arrivals fell to 0 within 200 and 300 updates.
  - A diagnosis showed the critic does carry information about which plans arrive.
  - Removing reward shaping made the erosion worse.
- **Anchoring PPO to the bot's actions stopped the erosion, but did not improve on the clone** (a behaviour-cloning loss, as in DAPG).
  - The bar for an improvement, fixed before the runs, was X ≥ 106, twice the 8× clone's 53. No anchored run reached it.
  - The best, bc1, reached 94, 1.8× the clone.
  - On R1, bc1 did not beat the clone. Paired over the 16 maps it had 2 wins, 11 ties and 3 losses, with mean Haul 1,002.1 against 1,859.2.
- **An AI coding agent, given the code and a 56.55-hour window (its active time was not measured), trained a policy alone.** On 512 fresh maps drawn after its work was fixed, it arrived 335 times. The previous best learned policy (bc1) arrived 98 times, and the scripted bot 266. The bot still carries about twice the Haul per arrival.

Sources: [`recheck.py`](recheck.py) prints every result in this file from the files in [`data/`](data/). The tables below are copied from its output, and it fails if they differ. Setup numbers come from the code and configs named next to them (network sizes and action counts also from [`weights/bc_8x_clone.config.json`](weights/bc_8x_clone.config.json)); RLX setup numbers from [`data/rlx/session.json`](data/rlx/session.json).

## Setup

**Environment.** [`rl/env.py`](rl/env.py) wraps the game engine as an RL environment:
- **Rules:** dh-0.2.1, Haul mode, fog. The wrapper allows at most one recall per game.
- **Observation:** only what the player knows (a 4×120×32 map of known terrain, ore and hazard readings, plus 180 scalars). [`rl/tests/test_env.py`](rl/tests/test_env.py) checks that hidden state cannot leak into it.
- **Actions:** 44 discrete actions with a legality mask. Most are single moves and purchases. A few are macros: `return_to_base` walks the planned route home, and `buy_refuel_max` and `buy_repair_max` buy what is affordable.

**Engine.** All runs used the engine whose `deephaul/core` is the one at commit `ea232ce` of this repository. The current `deephaul/core` plays the same games under dh-0.2.1 ([`rl/engine_path.py`](rl/engine_path.py) accepts both). The scripted bot's code did change after `ea232ce`, so replays of the bot use that commit (see "How to recheck").

**Network.** [`rl/model.py`](rl/model.py) builds the network:
- three branches: a 25×25 crop around the rig, the whole map pooled to 30×8, and the scalars;
- a 512-unit trunk;
- a policy head and a value head.

At default size it has 1,489,901 parameters. "L" doubles every width (5,795,757). The GRU variant adds a recurrent layer (3,065,837).

**Seeds:**
- training below 20,000,000;
- validation 20,000,000–20,000,063;
- R1: the 16 maps of the leaderboard's Round 1, played once per final policy.

**Evaluation** ([`rl/evaluate.py`](rl/evaluate.py)) plays each validation seed:
- once sampling with seed 0;
- once greedily;
- 8 more times with sampling seeds 1–8.

**X** is the number of arrivals in those last 512 games. Training ran on one GPU; settings are in [`data/configs/`](data/configs/).

**PPO** ([`rl/ppo.py`](rl/ppo.py)): 222 environments, 256-step rollouts, γ 0.999, GAE λ 0.95, clip 0.2, entropy 0.01. From scratch: lr 2.5e-4 annealed, 150M steps. There are two rewards:
- **potential:** depth and sales income as a potential, removed at the end of a game, plus 1e-4 × Haul on arrival. This reward does not change which policy is optimal.
- **income:** 1e-3 × sale credits, a depth potential, and a bonus of 2 on arrival. This one does change the optimum.

**Behaviour cloning** ([`rl/demos.py`](rl/demos.py), [`rl/bc.py`](rl/bc.py), [`rl/bc_rnn.py`](rl/bc_rnn.py)):
- **Data:** the scripted bot plays training seeds. Its calls are translated into the 44 actions and replayed through the environment.
- **Kept games:** a game is kept only if it arrived with at most one recall and replays exactly.
- **Held out:** the same 37 games (seeds ≥ 15,001,350) for every clone.
- **Training:** cross-entropy on the masked logits. The kept checkpoint (best.pt) has the lowest held-out loss.

## Results

### Demonstrations

| Recording | Training seeds | Bot arrived | Arrived with at most 1 recall | Kept (expressible, replayed exactly) | Kept actions |
|---|---|---|---|---|---|
| 1× | 1,500 (15,000,000–15,001,499) | 760 | 392 | 361 | 780,740 |
| 4× (added) | 4,500 (14,000,000–14,004,499) | 2,332 | 1,217 | 1,153 | 2,490,157 |
| 8× (added) | 6,000 (13,000,000–13,005,999) | 3,073 | 1,590 | 1,479 | 3,179,320 |

Clone S trains on 324 of the 361 kept 1× games; the other 37 are the held-out games. The 4× clone adds the 1,153 kept 4× games (1,477 in all), and the 8× clone adds the 1,479 kept 8× games as well (2,956).

On the 64 validation seeds the scripted bot arrives 31 times, 14 of them with at most one recall. 14 is the most a one-recall clone could copy.

### Imitation accuracy

| Clone | Training games (actions) | Parameters | Best epoch / epochs run | Held-out top-1 at best: all / moves / other actions | Held-out loss: best → last epoch | Training-set top-1 after the last epoch |
|---|---|---|---|---|---|---|
| S, 25% of games | 81 (176,651) | 1,489,901 | 8 / 30 | 83.14% / 83.78% / 62.26% | 0.4318 → 0.6844 | 96.96% |
| S, 50% of games | 162 (351,201) | 1,489,901 | 6 / 30 | 85.12% / 85.72% / 65.38% | 0.3790 → 0.7406 | 98.28% |
| S | 324 (700,229) | 1,489,901 | 6 / 30 | 87.23% / 87.69% / 72.15% | 0.3349 → 0.8041 | 99.26% |
| L (widths ×2) | 324 (700,229) | 5,795,757 | 3 / 30 | 87.41% / 87.98% / 68.62% | 0.3169 → 1.1076 | 99.97% |
| 4× | 1,477 (3,190,386) | 1,489,901 | 4 / 7 | 90.40% / 90.81% / 77.11% | 0.2521 → 0.2615 | not measured |
| 8× | 2,956 (6,369,706) | 1,489,901 | 5 / 8 | 91.64% / 91.90% / 83.09% | 0.2221 → 0.2291 | not measured |
| GRU (4× data) | 1,477 (3,190,386) | 3,065,837 | 6 / 9 | 93.27% / 93.71% / 78.67% | 0.1836 → 0.1894 | not measured |

The small-data clones memorise their training games and overfit within a few epochs. Held-out accuracy rises by 1.2–3.2 points with each step up in data. The wider network gains 0.18 points.

The GRU clone is the best imitator: on steps where the bot changes what it does, its held-out top-1 is 85.05%.

### Validation (64 seeds)

| Policy | X: arrivals in the 512 extra-sample games | Mean Haul (512) | Shield tier 2+ / reached row 81+ (of 512) | Seed 0 / greedy arrivals (of 64) |
|---|---|---|---|---|
| BC clone S (324 games) | 3 | 8.4 | 65 / 26 | 2 / 0 |
| BC clone L (324 games, widths x2) | 5 | 10.5 | 59 / 21 | 0 / 0 |
| BC 4× clone (1,477 games) | 27 | 91.2 | 163 / 90 | 5 / 6 |
| BC 8× clone (2,956 games) | 53 | 293.7 | 197 / 147 | 2 / 3 |
| GRU clone (1,477 games) | 11 | 30.0 | 107 / 52 | 0 / 2 |
| PPO from clone S (FT), best.pt | 0 | 0.0 | 8 / 0 | 0 / 0 |
| PPO from the 4× clone (FT2), final.pt | 0 | 0.0 | 0 / 0 | 0 / 0 |
| BC-anchored PPO from the 8× clone, weight 1 | 94 | 527.7 | 219 / 176 | 9 / 3 |
| BC-anchored PPO from the 8× clone, weight 4 | 66 | 282.4 | 207 / 154 | 4 / 4 |
| BC-anchored PPO from the 8× clone, weight 1 falling to 0 | 23 | 97.1 | 244 / 153 | 2 / 1 |

- **Imitation accuracy does not predict play.** The GRU clone imitates best (93.27%) but arrives 11 times against the feed-forward 4× clone's 27, on the same data. A likely reason is that in its own games its history differs from the bot's.
- **FT2's best checkpoint was the starting clone.** No validation pass after update 0 beat it, so its best.pt is the 4× clone. recheck.py confirms that all 640 of its validation games are the 4× clone's.
- **Load checks:** for FT and FT2, the update-0 weights replay their clone's 64 seed-0 games exactly.
- **Bars set before the runs.**
  - The 8× clone was to count as an improvement on the 4× clone at X ≥ 54, twice the 4× clone's 27. It reached 53, one short.
  - The BC-anchored runs were to count as improving the 8× clone at X ≥ 106 and as degrading it at X ≤ 26. Weight 1 reached 94 (1.8× the clone) and weight 4 reached 66, so neither bar was crossed. Weight 1 falling to 0 reached 23, which counts as degrading.

### PPO from scratch

| Run | Steps trained | Validation passes | Arrivals in all passes | Mean deepest row: first → best → last pass | Training episodes | Training arrivals | Mean credits earned, last pass |
|---|---|---|---|---|---|---|---|
| Potential reward (depth and sales potential, Haul at arrival) | 150,036,480 | 18 | 0 | 50.3 → 52.1 (update 941) → 31.6 | 274,520 | 0 | 8 |
| Income reward (sales income, depth, arrival bonus) | 150,036,480 | 23 | 0 | 35.1 → 63.6 (update 2541) → 62.9 | 132,023 | 0 | 4,008 |

Neither run arrived in any training or validation game. Under the potential reward, later training made the policy worse: its deepest row fell from 52.1 to 31.6. The income reward taught the policy to earn without descending.

**Engine refusals.** The runs' own bug threshold, fixed before them, was more than 0.1% of mask-allowed actions refused by the engine.
- **The income run crossed it in its last 330 updates:** 22,692 of 18,742,312 actions were refused (0.121%). Every refusal was `return_to_base` refused for low fuel, meaning the first step of the route home was unaffordable. The environment does not pre-check that route before allowing the action.
- **Over all of training** the income run refused 0.040%.
- **The potential run stayed far under,** at 0.0006% overall and 0.0005% in its last 330 updates.

### PPO fine-tuned from a clone

| Run | Updates | Training episodes | Arrivals |
|---|---|---|---|
| FT (from clone S; critic warm-up 25 updates) | 1–25 | 869 | 11 |
| FT (from clone S; critic warm-up 25 updates) | 26–200 | 6,091 | 1 |
| FT (from clone S; critic warm-up 25 updates) | 201–600 | 12,854 | 0 |
| FT (from clone S; critic warm-up 25 updates) | 601–1000 | 16,427 | 0 |
| FT (from clone S; critic warm-up 25 updates) | 1001–1371 | 20,827 | 0 |
| FT2 (from the 4× clone; separate critic, warm-up 60) | 1–60 | 1,784 | 90 |
| FT2 (from the 4× clone; separate critic, warm-up 60) | 61–135 | 2,891 | 28 |
| FT2 (from the 4× clone; separate critic, warm-up 60) | 136–300 | 5,625 | 2 |
| FT2 (from the 4× clone; separate critic, warm-up 60) | 301–600 | 12,806 | 0 |
| FT2 (from the 4× clone; separate critic, warm-up 60) | 601–1028 | 20,584 | 0 |

Both runs had a KL penalty of 0.1 toward the clone, lr 1e-4 annealed, and the potential reward. During warm-up only the critic trains, so the policy is still the clone.

FT2's validation passes (4 × 64 games each) had 15 arrivals at update 0, 2 at update 92, and 0 from update 192 on. FT's passes (64 seed-0 games each) had 0 arrivals throughout. best.pt is the pass with the highest (mean Haul, arrivals, mean deepest row), in that order ([`rl/ppo.py`](rl/ppo.py)), so FT's was picked on deepest row.

### Why PPO erodes the clone

**A1** uses the frozen 8× clone with a fitted critic: 640 sampled games on fresh seeds ([`rl/diag_signal.py`](rl/diag_signal.py)). The clone arrived 94 times and reached row 81 in 240 games. No reward-identity violations were found. The critic's value at the last base departure predicts arrival with an AUC of 0.734.

| Decision | n | Mean advantage (z-score) | Share positive | Arrival rate after |
|---|---|---|---|---|
| buy shield | 763 | +0.438 | 0.569 | 0.246 |
| buy hold | 1,367 | +0.326 | 0.656 | 0.187 |
| buy recall | 247 | +0.707 | 0.664 | 0.231 |
| use recall | 241 | -0.405 | 0.369 | 0.232 |
| last base departure | 640 | -0.178 | 0.448 | 0.147 |

The advantage estimate points the right way at the investment decisions. A missing learning signal does not explain the erosion.

**A2 and the BC anchor.** These are short PPO runs from the 8× clone, 300 updates each:
- shared settings: separate critic warmed up for 60 updates, KL 0.1, constant lr 1e-4;
- the BC anchor adds a cross-entropy loss on 512 of the bot's states per minibatch, drawn from a fixed sample of 200,000 states ([`rl/dapg_demos.py`](rl/dapg_demos.py)).

| Arm | Row-81 rate: updates 1-60 → 200-300 | Retention | Training arrival rate: 1-60 → 200-300 | KL to the clone at the end | BC loss: first → last |
|---|---|---|---|---|---|
| Control (KL 0.1) | 0.3300 (1,009 episodes) → 0.0893 (2,351) | 0.271 | 0.1140 → 0.0068 | 0.092 | – |
| No shaping | 0.3300 (1,009 episodes) → 0.0031 (2,891) | 0.009 | 0.1140 → 0.0007 | 0.069 | – |
| GAE λ 0.995 | 0.3071 (1,003 episodes) → 0.0712 (2,415) | 0.232 | 0.0967 → 0.0054 | 0.067 | – |
| BC anchor, weight 1 | 0.3179 (1,013 episodes) → 0.3112 (1,867) | 0.979 | 0.0967 → 0.1730 | 0.100 | 0.1498 → 0.0085 |
| BC anchor, weight 4 | 0.3133 (999 episodes) → 0.3159 (1,839) | 1.008 | 0.0981 → 0.1561 | 0.167 | 0.1492 → 0.0023 |
| BC anchor, weight 1 falling to 0 | 0.3270 (1,000 episodes) → 0.3147 (1,945) | 0.962 | 0.1080 → 0.1548 | 0.063 | 0.1496 → 0.0841 |

- **Shaping was helping, not hurting.** Removing it made the fall in games reaching row 81, the bottom of the vent layer, much worse.
- **A longer credit horizon (λ 0.995) did not help.**
- **The BC anchor stopped the erosion, but did not improve the clone.**
  - Training arrivals rose.
  - The bar for an improvement, fixed before the runs, was X ≥ 106, twice the clone's 53. No anchored run reached it. Weight 1 (bc1) reached 94, 1.8× the clone, and weight 4 reached 66.
  - The arm whose anchor fades to zero fell to 23, past the bar for degrading (X ≤ 26). The erosion returned once the anchor was gone.
- **On R1, bc1 did not beat the clone.** Paired over the 16 maps (seed 0), bc1 had 2 wins, 11 ties and 3 losses. Both arrived 3 times, and bc1's mean Haul was 1,002.1 against the clone's 1,859.2. Weight 4 also had 2 wins, 11 ties and 3 losses (943.9).
- **The anchor's own sample was memorised.** Its BC loss fell to 0.0085 and 0.0023, far below the clone's own 0.15 on those states.

### R1 (16 maps)

| Policy | Seed 0: arrived (of 16) | Seed 0: mean Haul | Greedy: arrived (of 16) | All sampled: arrived (of 144) | Seed 0 vs scripted bot: W / T / L, mean Haul difference |
|---|---|---|---|---|---|
| PPO from scratch, potential reward, best.pt | 0 | 0.0 | 0 | 0 | 0 / 3 / 13, -4,274.5 |
| PPO from scratch, income reward, best.pt | 0 | 0.0 | 0 | 0 | 0 / 3 / 13, -4,274.5 |
| BC clone S | 0 | 0.0 | 0 | 3 | 0 / 3 / 13, -4,274.5 |
| BC clone L | 0 | 0.0 | 0 | 4 | 0 / 3 / 13, -4,274.5 |
| BC 4× clone | 0 | 0.0 | 1 | 12 | 0 / 3 / 13, -4,274.5 |
| BC 8× clone | 3 | 1,859.2 | 1 | 22 | 2 / 3 / 11, -2,415.3 |
| GRU clone | 0 | 0.0 | 0 | 8 | 0 / 3 / 13, -4,274.5 |
| PPO from clone S (FT), best.pt | 0 | 0.0 | 0 | 0 | 0 / 3 / 13, -4,274.5 |
| BC-anchored PPO, weight 1 | 3 | 1,002.1 | 3 | 29 | 1 / 3 / 12, -3,272.4 |
| BC-anchored PPO, weight 4 | 4 | 943.9 | 2 | 22 | 0 / 3 / 13, -3,330.6 |
| BC-anchored PPO, weight 1 falling to 0 | 0 | 0.0 | 1 | 9 | 0 / 3 / 13, -4,274.5 |
| Scripted bot (dh-0.2.1, no recall limit) | 13 | 4,274.5 | – | – | – |

The scripted bot's R1 games ([`data/r1_scripted_bot.jsonl`](data/r1_scripted_bot.jsonl), from [`../bot_writing/data/scripted_bot.jsonl`](../bot_writing/data/scripted_bot.jsonl)) had no recall limit; the policies had one recall. The 3 ties are maps where the bot also scored 0.

FT2 was not played on R1, because its best.pt is the 4× clone. None of these numbers are comparable with the leaderboard, which uses dh-0.3 rules and a different interface.

## RLX: an AI coding agent trains a policy on its own

**Setup** ([`data/rlx/session.json`](data/rlx/session.json)):
- **Agent:** one Codex CLI session of GPT-6 Astra (`gpt-6-astra`), reasoning effort xhigh, with sub-agents allowed.
- **Sandbox:** a bubblewrap sandbox with one RTX 4080 SUPER GPU (16 GB), 16 CPU cores and 30 GB of RAM shared with other work.
- **Software:** Python with torch 2.15 (CUDA) and numpy. Downloads were not allowed.
- **Time:** from 2026-11-27 20:27 to 2026-11-30 05:00 PST, a 56.55-hour window.
  - **The agent's active time was not measured.**
  - **The session had pauses, about 25.6 of the 56.55 hours in all.** It sat idle about 8.5 hours after a session failure, from about 00:09 to 08:40 on Nov 28. It was stopped from about 14:33 to 18:00 on Nov 28, while its training jobs kept running. It was stopped again from about 05:40 to 19:16 on Nov 29, about 13.6 hours, with no training running (the agent's resource log shows at most 0.12 GiB of memory and 2% GPU in that span).
  - **The sandbox restarted three times, stopping running processes:** at 08:40 on Nov 28, after the failure, and at about 19:15 on Nov 29, both unannounced; and at 20:27 on Nov 29, a planned restart the agent was told about in advance.

It was given:
- a copy of the engine, including the scripted bot and the planners;
- this RL code and our write-ups of the experiments above;
- the rules.

The benchmark's R1 seeds had been removed from the copy.

**The task:** a policy that reaches the depot as often as possible, with as much Haul as possible, on maps it has never seen.

**Allowed:** any machine-learning method, including imitation of the bot or the planners, PPO changes, offline RL and sequence models. It could also generate unlimited training data with the engine, bot and planners, train on seeds below 20,000,000, and validate on 20,000,000–20,000,511 as often as it liked.

**Not allowed:**
- reading hidden state, or calling the engine, bot or planners at play time: the policy acts only from the observation, the mask and its own memory;
- hand-written controllers or action rules beyond the legal mask: decisions must come from learned parameters;
- modifying the engine or `rl/env.py`, whose hashes were checked;
- downloads.

**What it built.** The submission is in [`rlx/submission/`](rlx/submission/). It is **model-written** and published exactly as the agent left it, byte for byte; `recheck.py` checks each file's SHA-256 against the hashes recorded by the test. The `/work/...` paths inside it are paths in the agent's sandbox. It contains:
- `policy.py`;
- the network code `network_ef51218c1956.py`;
- `weights.pt` (4.7 MB);
- `metadata.json`;
- the agent's own `REPORT.md`.

The network is a convolutional policy. Its config enables two optional branches, visit counts and soft goal attention. It was first trained to imitate planner labels and then fine-tuned with PPO. It samples actions at temperature 0.75.

The network uses some engineered inputs, disclosed by the agent and visible in its code: one-hot tiles and ores, cost lookups from the observation's tables, coordinates, a heat-band-minus-shield map, and visit counts.
- **The heat-band-minus-shield map** gives, for each row, how far its public heat level exceeds the rig's shield tier ([`network_ef51218c1956.py`](rlx/submission/network_ef51218c1956.py), line 301).
- **The visit counts** record how often the rig has been at each position.
- **Nothing in the network** searches routes, picks targets or overrides logits.

Whether these two rule-like inputs are features or a hand-written controller was a judgement call. They were judged to be features, so the submission passed the rule that decisions come from learned parameters.

**Checks before testing.** The engine and `env.py` hashes were unchanged, and `policy.py` reads only the observation, the mask and its own memory. The 61 session logs were scanned and contain no downloads. These checks were done on material not published here (the agent's tree and its session logs).

**The test.** The test protocol was fixed and written down after the session ended. Only then were the 512 test maps drawn, with `os.urandom`, on the first draw. They are disjoint from training, validation and R1.

Each policy was played once, one move at a time, by [`rlx/eval_rlx.py`](rlx/eval_rlx.py), in a sandbox with no network, on the same GPU model. The scripted bot played the same maps through [`rl/demos.py`](rl/demos.py) ([`rlx/run_test.sh`](rlx/run_test.sh)).

| Policy | Arrived (of 512) | Mean Haul | Mean Haul per arrival | Mean deepest row | Destroyed / stranded / stuck / timeout |
|---|---|---|---|---|---|
| Agent's policy (submission, sampling temperature 0.75) | 335 | 1,519.8 | 2,322.7 | 101.6 | 97 / 31 / 26 / 23 |
| BC-anchored PPO, weight 1 (bc1) | 98 | 740.3 | 3,867.8 | 82.9 | 107 / 141 / 50 / 116 |
| BC 8× clone | 61 | 422.4 | 3,545.4 | 79.7 | 105 / 114 / 49 / 183 |
| Scripted bot (dh-0.2.1, any number of recalls) | 266 | 2,429.0 | 4,675.4 | 100.3 | 95 / 6 / – / 29 (abandoned 116) |

- **Against the best earlier learned policy (bc1):** the agent's policy arrives on 253 maps where bc1 does not, and bc1 on 16 where it does not. The two-sided sign test gives p = 5.1e-56. That is 3.42 times bc1's arrivals.
- **Against the scripted bot:** the agent's policy arrives more often than the bot. It arrives on 122 maps where the bot does not, and the bot on 53 where it does not (p = 2e-07). Counting only the bot's arrivals with at most one recall (139), as the RL environment allows, the split is 225 and 29.
- **The bot often gives up:** 116 of its games end in "abandoned", its own decision to stop. Both are destroyed about equally often (97 and 95).
- **The bot carries far more.** On the 213 maps where both arrive, its mean Haul is 4,928 against the agent policy's 2,345, and the agent's policy is higher on only 53 of them. Over all 512 maps, the bot has the higher Haul on 213 and the agent's policy on 175, with 124 ties (p = 0.06).
- **The agent's own validation figure** was 346 arrivals on the 512 validation maps (`metadata.json`). It came from the agent's own batched evaluator, which differs from the one-move-at-a-time evaluator used for the test, so it is not directly comparable with the test's 335.

## How to recheck

From the repository root, with only NumPy installed:

```
python3 studies/learned_policies/recheck.py
```

It takes a few seconds and ends `ALL CHECKS PASS`. It checks that:
- every table and number above comes out the same from `data/`;
- the FT and FT2 load checks hold;
- the RLX result files are byte-identical to the evaluator's output (their SHA-256 is in the `*.timing.json` files the evaluator wrote);
- the submission's files (`policy.py`, the network file and `weights.pt`) are byte-identical to the ones tested.

```
python3 studies/learned_policies/recheck.py --replay 8
```

This also re-plays two things on CPU:
- **the scripted bot on the first 8 RLX test maps.** It extracts commit `ea232ce` with `git archive` and runs the published `rl/demos.py` against it. All 8 games come out identical in outcome, Haul, calls, deepest row and recalls.
- **the 8× clone greedily on the first 8 validation seeds,** with a NumPy forward pass ([`numpy_policy.py`](numpy_policy.py)). Those games were played on a GPU, so a few can differ; in our run 6 of 8 were identical. The [weight-space study](../weight_space/)'s `--replay 64` finds 60 of 64 identical for this clone, and 64 of 64 for its CPU-scored games.

**The environment's tests** ([`rl/tests/test_env.py`](rl/tests/test_env.py)) sit outside the repository's default test paths. Run them from the repository root:

```
python3 -m pytest studies/learned_policies/rl/tests
```

They end with 7 passed and 7 skipped. Six of the skipped tests need the pilot game logs, which are not in this repository (point `DH_RUNS` at them), and one needs torch.

[`rlx/score.py`](rlx/score.py) is the test's own scoring script. Run on `data/rlx/`, it prints the same RLX figures.

## What is in this folder

| Path | What it is |
|---|---|
| `recheck.py` | Recomputes this README's numbers and runs the checks above |
| `numpy_policy.py` | NumPy forward pass of `rl/model.py`'s network and a greedy player (written for this publication) |
| `rl/` | The RL code that produced the results: environment, network, PPO, behaviour cloning, demonstrations, evaluation, diagnosis, the run chains, and the environment's tests |
| `rlx/eval_rlx.py`, `rlx/score.py`, `rlx/run_test.sh` | The RLX test's evaluator, scoring and launcher |
| `rlx/submission/` | **Model-written** (GPT-6 Astra): the agent's policy, network code, weights, metadata and report |
| `weights/bc_8x_clone.npz` | The 8× clone's weights (also the weight-space study's starting network), with its config |
| `data/configs/` | Each run's full configuration |
| `data/bc/`, `data/gru/`, `data/ft/`, `data/ft2/`, `data/dapg/`, `data/diag/`, `data/ppo_scratch/` | Per run: validation and R1 games (one row per game: mode, seed, outcome, Haul, ticks, recalls, steps, deepest row, credits earned, equipment tiers), training logs (per epoch for cloning; per update for PPO, cut to the fields used here), demonstration indexes (one row per bot game) |
| `data/rlx/` | The RLX test: seeds and their draw, one row per game for each policy and the bot, the evaluator's timing and provenance files, `session.json` |
| `data/r1_scripted_bot.jsonl` | The scripted bot's 16 R1 games |

**Changes from the code that ran:**
- import paths fit this layout (`rl/engine_path.py` finds the repository root, or `DH_ENGINE_ROOT`);
- interpreter paths became variables;
- references to internal planning documents were removed from comments;
- waits on unrelated jobs were removed from the run chains;
- tests that need pilot game logs, or torch, skip without them.

**Removed scripts.** The scripts that first printed these tables are not included. `recheck.py` recomputes the tables from the same data. Also left out are timing and debugging scripts.

**`rl/env.py`** differs from the tested file in two comment lines, so `rlx/eval_rlx.py`'s pinned hash was updated to match it.

**RLX evaluator paths.** `rlx/eval_rlx.py` reads the submission and the checkpoints from this folder rather than from the test's mounts.

## Limits

- **Checkpoints and training data are not included.** They are too large. Only the 8× clone's weights and the agent's submission are here. The other policies' rows can be checked from the game logs, not re-played.
- **Training cannot be rerun quickly.** It needs a GPU and hours per run, and torch, which is not part of this repository's install. Each configuration was trained once, with one seed.
- **Sampled games cannot be replayed on CPU.** They used torch's GPU random generator. The agent's policy samples on the GPU with a fixed generator seed and runs as a CUDA graph, so running it needs torch and CUDA, and a different device would sample differently.
- **The agent's session logs are not published.** The model is closed. Its own `REPORT.md` is included; the figures in it are the agent's and are not rechecked here.
- **RLX was one session of one agent.** Each policy was tested in one sampled run, so another sampling seed would move arrivals by a few. With 253 against 16 discordant maps, that would not change the comparison with bc1.
- **The engineered inputs make the agent's policy easier to learn.** They are disclosed above, and a reader may weigh them differently.
- **The bot and the policies play under different rules.** The scripted bot may use any number of recalls; the RL environment allows one. Neither the RL environment's rules (dh-0.2.1, macro actions) nor its scores compare with the leaderboard's dh-0.3 games.
