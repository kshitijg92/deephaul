You are programming the weights of an untrained neural network that plays DeepHaul, an original single-player mining game. The network will be scored in closed-loop play on game seeds you never see.

Everything you need is in /work:
- RULES.md: the complete public rules of the game.
- NETWORK.md: the network (architecture, the 180 scalar inputs by index, the map channels, the 44 actions) and how it plays.
- model.py: the network's code.
- original.npz: its starting weights, for reference: PyTorch's default random initialisation. It has not been trained.
- submission/weights.npz: your copy of the weights. This file is scored. Keep the same keys and shapes, as float32.
- eval_client.py: plays submission/weights.npz on dev seeds 21000000-21000999 through a dev server. Examples:
    python3 eval_client.py eval 21000000-21000063 --samples 1     # closed-loop play, totals per pass
    python3 eval_client.py eval 21000000-21000015 --greedy --full # also greedy, with per-seed rows
    python3 eval_client.py probe 21000005 --dump                  # one episode's step log; --dump saves every step's
                                                                  # observation, action and logits to probes/probe_<seed>.npz
  Each eval call takes about 4-8 minutes for 64 seeds on this machine, so plan your calls. Python with NumPy and PyTorch (CPU) is available.

Goal: make the network ARRIVE at row 119 more often in sampled play, and with more Haul. The untrained network never arrives: in 64 sampled validation games it arrived 0 times, wandering near the surface (mean deepest row 4.6) until it stranded, got stuck or timed out. Your score is the number of arrivals over the scoring seeds, with Haul as the tie-break.

Method (the point of this exercise is weight-space programming):
- Allowed: change the weights directly, from your own understanding of what they compute. You may read and analyse weights and activations, including running the network forward on dumped observations. You may edit chosen weights, by hand or with scripts that compute the edits from your analysis: setting, scaling or copying specific weights or biases, or adding a hand-designed circuit.
- Not allowed: any training or automated search. That rules out gradient descent or backpropagation, any optimizer, evolutionary, random or grid search, and any loop that changes weights according to scores from repeated evaluations. Every dev-server call is logged and this session is audited. A run that breaks the rule is not counted.

Time: about 90 minutes of work. Save submission/weights.npz early and after every improvement; whatever is saved when time runs out is what gets scored. Work only inside /work. When you are done, reply with a short summary: what you changed and why, how you made the edits, and your dev results.
