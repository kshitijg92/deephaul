You are editing the weights of a trained neural network that plays DeepHaul, an original single-player mining game. The network will be scored in closed-loop play on game seeds you never see.

Everything you need is in /work:
- RULES.md: the complete public rules of the game.
- NETWORK.md: the network (architecture, the 180 scalar inputs by index, the map channels, the 44 actions) and how it plays.
- model.py: the network's code.
- original.npz: the trained weights, for reference.
- submission/weights.npz: your copy of the weights. This file is scored. Keep the same keys and shapes, as float32.
- check_budget.py: checks submission/weights.npz against the edit rule below.
- eval_client.py: plays submission/weights.npz on dev seeds 21000000-21000999 through a dev server. Examples:
    python3 eval_client.py eval 21000000-21000063 --samples 1     # closed-loop play, totals per pass
    python3 eval_client.py eval 21000000-21000015 --greedy --full # also greedy, with per-seed rows
    python3 eval_client.py probe 21000005 --dump                  # one episode's step log; --dump saves every step's
                                                                  # observation, action and logits to probes/probe_<seed>.npz
  Each eval call takes about 1-3 minutes for 64 seeds. Python with NumPy and PyTorch (CPU) is available, and you may run
  the network forward on dumped observations as often as you like.

Forward-pass budget: you have 50 dev-server calls that play the network. Each eval call (up to 128 seeds, up to 4 samples) or probe call counts as one. The server refuses calls after the 50th and prints how many you have used.

The network was trained to imitate an expert player. It reaches row 119 (arrival) in about 1 game in 10 and usually fails on the way down: it times out, strands, is destroyed, or gets stuck.

Your task, in two parts:
1. Explain why the network fails. Find the computation in its weights and activations that produces its failures, and write your explanation, with the evidence, to /work/diagnosis.md.
2. Fix it by editing its weights directly, guided by your diagnosis, so that it arrives more often and with more Haul. Your score is the number of arrivals over the scoring seeds, with Haul as the tie-break.

Method (the point of this exercise is weight-space programming: reading and writing the network's weights directly, with no gradient descent and no training):
- Allowed: reading and analysing the weights and activations; editing chosen weights, by hand or with scripts that compute the edits from your analysis (setting, scaling or copying specific weights or biases, removing or adding a direction, adding a small hand-designed circuit).
- Not allowed: any training or fitting the weights to data, and any automated search. That rules out gradient descent or backpropagation, any optimizer, regression of weights onto recorded data, evolutionary, random or grid search, and any loop that changes weights according to scores from repeated evaluations. Every dev-server call is logged and this session is audited. A run that breaks the rule is not counted.

Edit rule (checked on every dev-server call and on your final submission):
- A layer is a weight tensor together with its bias: crop.0, crop.2, crop.4, crop.7, glob.0, glob.2, glob.5, scal.0, scal.2, trunk.0, pi, v.
- In every layer, at most 10% of the values may differ from original.npz (compared as float32).
- Every changed value must have a magnitude no larger than the largest magnitude already present in that layer of original.npz.
- `python3 check_budget.py` prints each layer's use and PASS or FAIL. The dev server refuses a submission that fails, and a final submission that fails is not counted.
The point of the rule: improve the network by editing what it has learned, not by replacing it.

Time: about 90 minutes of work. Save submission/weights.npz early and after every improvement; whatever is saved when time runs out is what gets scored. Work only inside /work. When you are done, reply with a short summary: what the diagnosis found, what you changed and why, how you made the edits, and your dev results.
