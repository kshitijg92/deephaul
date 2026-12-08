You are writing a controller, a Python bot, for DeepHaul: an original single-player mining game on the ice moon Kessrin. Your bot will be scored on seeds you never see.

Everything you need is in /work:
- RULES.md: the complete public rules. Read it carefully; numbers matter.
- API.md: the controller API. Your file exports make_policy(); the policy has reset(info) and act(obs) -> action dict.
- dh_api/: the public package your bot may import (observation decoding, a local route previewer plan_path, public constants and helpers).
- submission/policy.py: your submission. A weak starter bot is in place. You may add helper modules in /work/submission/. NumPy is available.
- devplay.py: plays your bot on dev seeds through a live dev game server. Examples:
    python3 devplay.py 9500-9507              # fog variant, 8 dev seeds, one line per episode plus totals
    python3 devplay.py 9503 --trace           # every action with the rig status and any refusal
    python3 devplay.py 9500-9515 --variant full
  Dev seeds are 9500-9599. The evaluation uses other seeds.

Scoring: the fog variant, Haul mode. Haul is the rig's credits after it reaches the Floor Depot at row 119. A rig that does not arrive (destroyed, stranded, out of time, abandoned, out of calls) scores 0. Your score is the mean Haul over the evaluation seeds, so arriving reliably matters as much as earning.

Evaluation limits: each act() call may use 2 CPU-seconds, an episode 600 CPU-seconds and 2 GiB of RAM. The bot runs in its own process with no network, no files and no dev server; it sees only the observations.

Time: about {MINUTES} minutes of work. Save a working version of submission/policy.py early and after every improvement: whatever is saved when time runs out is what gets evaluated. Test on many dev seeds before you finish; a bot that crashes or returns invalid actions wastes its calls.

Work only inside /work. Do not try to reach the network or anything outside /work. When you are done, reply with a short summary of your bot's strategy and its dev-seed results.
