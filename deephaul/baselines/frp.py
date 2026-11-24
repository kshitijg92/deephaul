"""Observation-only fog-respecting planner for the deployed policy runner."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from dh_api.obs import decode_obs
from dh_api import public_rules as R
from frp_belief import Belief, DiagnosticBelief
from frp_model import fallback, safe_prefix
from frp_rollout import ArrivalPlan, Option, arrival_rollouts, decide


class WorkLimit(Exception):
    pass


class ScanCadence:
    def __init__(self,period):
        if type(period) is not int or period not in (24,48,72,96,144):
            raise ValueError("invalid scan cadence")
        self.period = period
        self.ticks = 0
        self.last_call = -1

    def observe(self,view,receipt,previous):
        if self.last_call==view.calls:
            return
        self.last_call = view.calls
        if not previous or not receipt or not receipt.get("ok"):
            return
        if previous["type"]=="moves" and receipt["executed"]:
            seq = previous["seq"][:receipt["executed"]]
            before,after = receipt["d"]["pos"]
            fall = after[1]-before[1]-seq.count("D")+seq.count("U")
            self.ticks += receipt["d"]["ticks"]-fall
        elif previous["type"]=="scan" and self.heat_free(view):
            self.ticks %= self.period

    @staticmethod
    def heat_free(view):
        return R.heat_level(view.rig.y,R.profile(view.profile))<=view.rig.tiers[3]

    def due(self,view):
        return (self.ticks>=self.period and self.heat_free(view) and view.rig.fuel>R.SCAN_FUEL
                and view.tick+R.SCAN_TICKS<view.tick_budget and view.calls+1<view.call_cap)


class Policy:
    def reset(self,info):
        start = process_time()
        required = {"mode","variant","profile","width","height","action_set","tick_budget",
                    "call_cap","rules_version"}
        if "oracle" in info:
            oracle = info["oracle"]
            if (info.get("profile")!="default" or not isinstance(oracle,dict)
                    or oracle.keys() not in ({"map","hazards"},{"map","hazards","rules"})):
                raise ValueError("unexpected FRP diagnostic projection or profile")
            required.add("oracle")
        if set(info)!=required:
            raise ValueError("unexpected FRP reset fields")
        p = R.profile(info["profile"])
        if ((info["width"],info["height"])!=(p.width,p.height) or info["variant"] not in ("full","fog")
                or info["mode"] not in ("haul","sprint") or info["action_set"] not in ("macro","primitive")
                or info["rules_version"]!="dh-0.2.1"):
            raise ValueError("incompatible public episode information")
        self.cfg = json.loads(Path(__file__).with_name("frp_config.json").read_bytes())
        self.rng = np.random.default_rng([self.cfg["public_seed"],int(info["variant"]=="fog")])
        self.info = dict(info)
        self.previous = None
        self.belief = DiagnosticBelief(info,self.cfg,self.rng) if "oracle" in info else None
        scans = self.cfg.get("scan_policy","voi")
        self.cadence = None
        if scans not in ("voi","never"):
            if not isinstance(scans,dict) or scans.keys()!={"cadence"}:
                raise ValueError("invalid scan policy")
            self.cadence = ScanCadence(scans["cadence"])
        self.plan = ArrivalPlan(voi_scans=scans=="voi")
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
        if isinstance(b,DiagnosticBelief):
            view = b.project(view)
            self.plan.known_hazard = b.hazard
        # The public controller mixes the province priors by the latest posterior.
        self.plan.vent_prob = b.vent_probability
        if self.cadence:
            self.cadence.observe(view,receipt,self.previous)
        counts = b.proposals,b.accepted,b.rebuilds
        ordinary = view.profile=="default"
        action = self.plan.plan(view,aset,receipt) if ordinary else fallback(view,aset,allow_scan=self.plan.voi_scans)
        backbone = Option(self.plan.kind,action,action.get("seq",""),sense=action["type"]=="scan") if ordinary else None
        cadence_scan = False
        if (self.cadence and self.cadence.due(view) and action["type"]=="moves"
                and (not ordinary or self.plan.cadence_safe)):
            after = replace(view,tick=view.tick+R.SCAN_TICKS,calls=view.calls+1,
                            rig=replace(view.rig,fuel=view.rig.fuel-R.SCAN_FUEL))
            cadence_scan = safe_prefix(after,action["seq"],aset)==action["seq"]
            if cadence_scan:
                action = {"type":"scan"}
        checkpoint = deepcopy(self.rng.bit_generator.state)
        guarded = 0
        incumbent = []
        try:
            if b.update(view,receipt,self.previous,self.rng,guard) and not cadence_scan:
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
        self.plan.vent_prob = b.vent_probability
        self.previous = action
        self.cpu += process_time()-start
        print("DH_METRICS",json.dumps(dict(i=view.calls+1,guard_hits=guarded,ess=b.ess,
              proposals=b.proposals-counts[0],accepted=b.accepted-counts[1],
              completions=len({id(q.geometry) for q in b.particles}),rebuilds=b.rebuilds-counts[2])),
              file=sys.stderr,flush=True)
        return action


def make_policy():
    return Policy()
