"""The frozen buy-nothing dive policy (§6.5)."""

from dh_api.obs import decode_obs
from dh_api.policy import Action, EpisodeInfo, Obs, Policy
from dh_api.public_rules import profile

if __package__:
    from .random_agent import _DIRECTIONS, _KEEL, _move_admissible
else:
    from random_agent import _DIRECTIONS, _KEEL, _move_admissible


class _DivePolicy:
    def reset(self, info: EpisodeInfo) -> None:
        self._horizontal = "R"

    def act(self, obs: Obs) -> Action:
        kv = decode_obs(obs)
        x, y = kv.rig.x, kv.rig.y
        status = obs["status"]
        if _move_admissible(kv, profile(kv.profile), "D", status["cargo_mass"], status["cargo_cap"]):
            return {"type": "moves", "seq": "D"}
        if y + 1 == kv.height or kv.know.terrain_k[y + 1, x] != _KEEL:
            return {"type": "moves", "seq": "D"}

        row = kv.know.terrain_k[y + 1]
        gap = min((col for col, terrain in enumerate(row) if terrain not in (0, _KEEL)),
                  key=lambda col: (abs(col - x), col), default=None)
        if gap is not None:
            return {"type": "moves", "seq": "L" if gap < x else "R"}

        next_x = x + _DIRECTIONS[self._horizontal][0]
        if not 0 <= next_x < kv.width or kv.know.terrain_k[y, next_x] == _KEEL:
            self._horizontal = "L" if self._horizontal == "R" else "R"
        return {"type": "moves", "seq": self._horizontal}


def make_policy() -> Policy:
    return _DivePolicy()
