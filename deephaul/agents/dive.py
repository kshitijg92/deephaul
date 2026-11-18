"""The frozen buy-nothing dive policy (§6.5)."""

from dh_api.obs import decode_obs
from dh_api.policy import Action, EpisodeInfo, Obs, Policy
from dh_api.public_rules import TERRAIN_GLYPHS


_KEEL = TERRAIN_GLYPHS.index("X")


class _DivePolicy:
    def reset(self, info: EpisodeInfo) -> None:
        self._horizontal = "R"

    def act(self, obs: Obs) -> Action:
        kv = decode_obs(obs)
        x, y = kv.rig.x, kv.rig.y
        # Both downward branches emit D. Only known keel triggers a detour.
        if y + 1 == kv.height or kv.know.terrain_k[y + 1, x] != _KEEL:
            return {"type": "moves", "seq": "D"}

        row = kv.know.terrain_k[y + 1]
        gap = min((col for col, terrain in enumerate(row) if terrain not in (0, _KEEL)),
                  key=lambda col: (abs(col - x), col), default=None)
        if gap is not None:
            return {"type": "moves", "seq": "L" if gap < x else "R"}

        next_x = x + (1 if self._horizontal == "R" else -1)
        if not 0 <= next_x < kv.width or kv.know.terrain_k[y, next_x] == _KEEL:
            self._horizontal = "L" if self._horizontal == "R" else "R"
        return {"type": "moves", "seq": self._horizontal}


def make_policy() -> Policy:
    return _DivePolicy()
