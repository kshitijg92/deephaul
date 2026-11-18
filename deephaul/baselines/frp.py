"""Observation-only fog-respecting planner for the deployed policy runner."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from dh_api.obs import decode_obs
from dh_api import public_rules as R
from frp_belief import Belief
from frp_model import fallback, safe_prefix
from frp_rollout import decide


class WorkLimit(Exception):
    pass


class Policy:
    def reset(self,info):
        start = process_time()
        required = {"mode","variant","profile","width","height","action_set","tick_budget",
                    "call_cap","rules_version"}
        if set(info)!=required:
            raise ValueError("ordinary FRP reset requires exactly the public episode fields")
        p = R.profile(info["profile"])
        if ((info["width"],info["height"])!=(p.width,p.height) or info["variant"] not in ("full","fog")
                or info["mode"] not in ("haul","sprint") or info["action_set"] not in ("macro","primitive")
                or info["rules_version"]!="dh-0.2.1"):
            raise ValueError("incompatible public episode information")
        self.cfg = json.loads(Path(__file__).with_name("frp_config.json").read_bytes())
        self.rng = np.random.default_rng([self.cfg["public_seed"],int(info["variant"]=="fog")])
        self.info = dict(info)
        self.previous = self.belief = None
        self.queued = ""
        self.guards = 0
        self.cpu = process_time()-start

    def act(self,obs):
        start = process_time()
        def guard():
            if process_time()-start>=1.7 or self.cpu+process_time()-start>=540:
                raise WorkLimit
        view = decode_obs(obs)
        if any(getattr(view,k)!=self.info[k] for k in
               ("mode","variant","profile","width","height","tick_budget","call_cap")):
            raise ValueError("observation differs from reset")
        aset = self.info["action_set"]
        receipt = obs["last_receipt"]
        if self.belief is None:
            self.belief = Belief(view,self.cfg)
        b = self.belief
        counts = b.proposals,b.accepted,b.rebuilds
        interrupted = receipt and (not receipt.get("ok") or receipt.get("interrupted"))
        if interrupted:
            self.queued = ""
        action = fallback(view,aset,self.queued)
        checkpoint = deepcopy(self.rng.bit_generator.state)
        guarded = 0
        incumbent = []
        try:
            guard()
            if b.update(view,receipt,self.previous,self.rng,guard):
                safe = safe_prefix(view,self.queued,aset)
                predictable = safe and receipt and not (receipt.get("revealed_tiles") or
                                 receipt.get("learned") or receipt["d"]["hull"] or interrupted)
                if predictable and not obs["status"]["at_base"]:
                    action = {"type":"moves","seq":safe}
                    self.queued = self.queued[len(safe):]
                elif not (view.rig.y==view.height-2 and action=={"type":"moves","seq":"D"}):
                    option = decide(view,b,self.rng,self.cfg,aset,guard,incumbent)
                    if option:
                        action = option.action
                        self.queued = option.seq[len(action.get("seq","")):] if action["type"]=="moves" else ""
        except WorkLimit:
            guarded = 1
            self.guards += 1
            if incumbent:
                action = incumbent[-1].action
            else:
                self.rng.bit_generator.state = checkpoint
            self.queued = ""
        self.previous = action
        self.cpu += process_time()-start
        print("DH_METRICS",json.dumps(dict(i=view.calls+1,guard_hits=guarded,ess=b.ess,
              proposals=b.proposals-counts[0],accepted=b.accepted-counts[1],
              completions=len({id(q.geometry) for q in b.particles}),rebuilds=b.rebuilds-counts[2])),
              file=sys.stderr,flush=True)
        return action


def make_policy():
    return Policy()
