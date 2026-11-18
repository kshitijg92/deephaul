from collections import deque
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest

from deephaul.core.hashing import canon,state_hash,state_record
from deephaul.schemas.validate import validate
from deephaul.testing import stub_engine as E
from deephaul.testing.fixtures import tiny_world

DATA=Path(__file__).resolve().parents[2]/"deephaul/testing/fixtures"
V=json.loads((DATA/"exact_evidence.json").read_bytes())
OBJECTS=V["objects"]
CONFIGS={"one-step":(4,2,5),"zero-arrival":(4,0,0),"short-fuel":(3,0,0),"one-chunk":(4,1,7),"short-cargo":(3,2,5)}

def sha(obj):
    return sha256(canon(obj)).hexdigest()

def initial(name):
    y,count,money=CONFIGS[name]
    config=E.make_config(profile="tiny-stub",variant="full",tick_budget=2,call_cap=1)
    state=E.initial_state(tiny_world("stub"),config)
    rig=replace(state.rig,y=y,cargo=(count,0,0,0,0,0),credits=money,fuel=1)
    return E.initial_state(state.world,config,rig=rig)

def verify(table,report,backend,*,opened=None,purchases=()):
    validate("exact_labels",table)
    if opened is None:
        opened=initial(report["fixture"])
    assert opened.calls+1 == opened.config.call_cap
    idle=dict(mode="idle",start=None,prefix="",remaining=0)
    root=state_record(opened)
    assert table["initial_state_hash"]==state_hash(opened)==report["initial_state_hash"]
    assert table["root"]==sha(dict(state=root,batch=idle))
    by_id={r["id"]:r for r in table["rows"]}
    assert [r["id"] for r in table["rows"]]==sorted(by_id)
    paths=deque([(table["root"],opened)])
    visited=set()
    while paths:
        ident,state=paths.popleft()
        if ident in visited:
            continue
        visited.add(ident)
        row=by_id[ident];batch=row["key"]["batch"]
        assert ident==sha(row["key"]) and row["key"]["state"]==state_record(state)
        choices=[]
        if state.outcome=="running":
            choices=[dict(kind="extend",dir=d) for d in "UDLR"]
            if batch["mode"]=="open":
                choices.append(dict(kind="close"))
            else:
                choices.append(dict(kind="act",action={"type":"end_run"}))
                choices.extend(dict(kind="act",action=dict(type="buy",item=item)) for item in purchases)
                for n in range(1,state.rig.cargo[0]+1):
                    choices.append(dict(kind="act",action=dict(type="jettison",items={"h":n})))
        assert [e["choice"] for e in row["edges"]]==sorted(choices,key=canon)
        for edge in row["edges"]:
            choice=edge["choice"]
            next_batch=idle
            if choice["kind"]=="act":
                after,_=backend.step(state,choice["action"])
            elif choice["kind"]=="close":
                after,_=backend.step(opened,dict(type="moves",seq=batch["prefix"]))
            else:
                d=choice["dir"];seq=batch["prefix"]+d
                before=replace(state,calls=state.calls+1,invalid_streak=0) if batch["mode"]=="idle" else state
                after,events,refusal=backend.primitive_step(before,d)
                if (refusal or after.outcome!="running" or after.tick>=after.config.tick_budget
                        or any(e["e"] in ("gas","cave") for e in events)):
                    after,_=backend.step(opened,dict(type="moves",seq=seq))
                else:
                    next_batch=dict(mode="open",start=root,prefix=seq,remaining=64-len(seq))
            actual=sha(dict(state=state_record(after),batch=next_batch))
            assert actual==edge["successor"]
            # These one-call controls have no running idle successors to dominate.
            assert edge["dominated_by"] is None
            paths.append((actual,after))
    assert visited==set(by_id)
    assert report["unique_labels"]==len(by_id)
    assert report["expanded_labels"]==sum(bool(r["edges"]) for r in by_id.values())
    assert report["successor_count"]==sum(len(r["edges"]) for r in by_id.values())
    arrivals=[r["key"]["state"]["rig"]["credits"] for r in by_id.values() if r["key"]["state"]["outcome"]=="arrived"]
    assert max(arrivals,default=None)==report["optimum"]


@pytest.mark.parametrize("control",OBJECTS[V["brute_force_sha"]],ids=lambda v:v["fixture"])
def test_certified_miniatures_by_independent_brute_force(control):
    report=OBJECTS[control["exact_digest"]]
    table=OBJECTS[report["labels_sha"]]
    assert sha(report)==control["exact_digest"] and sha(table)==report["labels_sha"]
    validate("exact_report",report)
    verify(table,report,E)
    # One fuel unit permits at most one displacement. Ending or jettisoning
    # consumes the single call. A surviving arrival can only be a downward move.
    s=initial(report["fixture"])
    after,_=E.step(s,dict(type="moves",seq="D"))
    optimum=E.haul(after) if after.outcome=="arrived" else None
    assert optimum==control["optimum"] and control["agrees"]
    assert report["status"]==("OPTIMAL" if optimum is not None else "NO_ARRIVAL")
    if optimum is not None:
        assert report["witness_actions"]==[dict(type="moves",seq="D")]
    else:
        assert report["witness_actions"] is None


@pytest.mark.parametrize("mutation",V["mutations"],ids=lambda m:m["reason"])
def test_corrupt_closure_even_with_valid_witness(mutation):
    report=OBJECTS[OBJECTS[V["brute_force_sha"]][0]["exact_digest"]]
    table=deepcopy(OBJECTS[report["labels_sha"]])
    row=next(r for r in table["rows"] if r["key"]["batch"]["mode"]==mutation["mode"] and r["edges"])
    edge=next(e for e in row["edges"] if e["choice"]==mutation["choice"])
    if mutation["mutation"]=="remove":
        row["edges"].remove(edge)
    else:
        edge["dominated_by"]=table["root"]
    with pytest.raises(AssertionError):
        verify(table,report,E)


def test_cap_exit_cannot_supply_a_certificate():
    report=OBJECTS[V["unknown_sha"]]
    for reason in ("label_cap","cpu_cap"):
        validate("exact_report",dict(report,cap_reason=reason))
    from deephaul.core.types import SchemaError
    with pytest.raises(SchemaError):
        validate("exact_report",dict(report,labels_sha="0"*64))
