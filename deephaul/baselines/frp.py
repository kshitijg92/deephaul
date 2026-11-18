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
from frp_model import fallback
from frp_rollout import ArrivalPlan, Option, arrival_rollouts, decide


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
        self.plan = ArrivalPlan()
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
        ordinary = view.profile=="default"
        action = self.plan.plan(view,aset,receipt) if ordinary else fallback(view,aset)
        backbone = Option(self.plan.kind,action,action.get("seq",""),sense=action["type"]=="scan") if ordinary else None
        checkpoint = deepcopy(self.rng.bit_generator.state)
        guarded = 0
        incumbent = []
        try:
            if b.update(view,receipt,self.previous,self.rng,guard):
                if ordinary and self.plan.kind=="arrival" and self.plan.options:
                    option=arrival_rollouts(view,b,backbone,self.plan,self.rng,self.cfg,aset,guard)
                    action=option.action
                    if option.kind=="collect":
                        self.plan.begin_collect(view,option)
                elif not ordinary or self.plan.admit is not None:
                    option=decide(view,b,self.rng,self.cfg,aset,guard,incumbent,backbone,self.plan)
                    if option is not None:
                        action=option.action
        except WorkLimit:
            guarded = 1
            self.guards += 1
            self.rng.bit_generator.state = checkpoint
        self.previous = action
        self.cpu += process_time()-start
        print("DH_METRICS",json.dumps(dict(i=view.calls+1,guard_hits=guarded,ess=b.ess,
              proposals=b.proposals-counts[0],accepted=b.accepted-counts[1],
              completions=len({id(q.geometry) for q in b.particles}),rebuilds=b.rebuilds-counts[2])),
              file=sys.stderr,flush=True)
        return action


def make_policy():
    return Policy()
