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
