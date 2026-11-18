# DeepHaul controller API

Supply a `policy.py` file exporting `make_policy()`. The runner creates one policy per episode. Implement
`reset(info)` to start the episode and `act(obs)` to return an action object at each call. You may implement
`answer_probe(obs, probe)` to return optional probe answers. A probe runs in a discarded copy of the policy process.

Import the controller-facing types from `dh_api.policy`. `EpisodeInfo` gives the mode, variant, profile, dimensions,
action set, tick budget, call cap and rules version. Only the trusted random baseline receives a baseline RNG state, and only
diagnostic episodes receive an oracle.

```python
from dh_api.obs import decode_obs
from dh_api.local_preview import plan_path

class Policy:
    def reset(self, info):
        self.info = info

    def act(self, obs):
        kv = decode_obs(obs)
        target = (kv.rig.x, min(kv.height - 1, kv.rig.y + 1))
        estimate = plan_path(kv, target, objective="fuel", avoid_flagged=True)
        if estimate and estimate["seq"]:
            return {"type": "moves", "seq": estimate["seq"][:1]}
        return {"type": "scan"}

def make_policy():
    return Policy()
```

Observations contain the rig status, public reply from the last call, terrain and ore knowledge, and cumulative
hazard readings. The ASCII and JSON-only views preserve the same data. `plan_path` operates on the decoded
`KnowledgeView` using only that data and costs no game calls. It returns a `PlanEstimate` or `None`.
`dh_api.public_rules` exports the public constants, helpers and rules document hash.

Submit one action dictionary per call. For example, `{"type":"moves","seq":"D"}` moves down one tile.
Use `move_to` with coordinates to request a preview and `confirm: true` with its plan ID to commit it.
A primitive-mode episode accepts single-direction movement batches. Other action families are scan, buy,
sell, switch_bit, use, jettison and end_run. A terminal preview carries both end and cargo_lost. Each policy call may use up to 2 CPU-seconds, with 600 CPU-seconds and
2 GiB of RAM per episode. NumPy is available. A policy can keep memory during its own episode. Its filesystem is
read-only apart from a private temporary filesystem, and it has no network access.
