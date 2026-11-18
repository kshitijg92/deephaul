"""Exercise the public fallback alone, with no posterior or guard timing noise."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from dev_panel import deploy, engine
from deephaul.core.wire import public_reply


def trial(start, stop, variants, trace=False):
    with TemporaryDirectory() as tmp:
        bundle = deploy(Path(tmp))
        sys.path[:0] = [str(bundle.root), str(bundle.root/"submission")]
        from dh_api.obs import decode_obs
        from frp_rollout import ArrivalPlan
        for seed in range(start,stop):
            for variant in variants:
                config = engine.make_config(variant=variant)
                state = engine.reset(seed, config)
                plan = ArrivalPlan()
                obs = engine.observe(state)
                while obs["status"]["outcome"] == "running":
                    view = decode_obs(obs)
                    action = plan.plan(view, "macro",obs.get("last_receipt"))
                    if trace:
                        r=view.rig
                        print(seed,variant,view.calls,view.tick,(r.x,r.y),r.fuel,r.hull,r.credits,r.cargo,plan.kind,action,flush=True)
                    state, reply = engine.step(state, action)
                    obs = engine.observe(state) | {"last_receipt": public_reply(reply)}
                s=obs["status"]
                print(seed,variant,s["outcome"],s["credits"],s["tick"],s["calls_used"],s["pos"],s["tiers"],flush=True)


if __name__=="__main__":
    trial(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3].split(","),"trace" in sys.argv[4:])
