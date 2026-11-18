"""Construct bounded one-call proof graphs. Every terminal and interrupted prefix is retained."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.testing import stub_engine as engine
from deephaul.testing.fixtures import tiny_world

DATA = Path("deephaul/testing/fixtures")


def digest(obj):
    return sha256(canon(obj)).hexdigest()


def opening(y, quantity, credits):
    cfg = engine.make_config(profile="tiny-stub",variant="full",tick_budget=2,call_cap=1)
    s = engine.initial_state(tiny_world("stub"),cfg)
    return engine.initial_state(s.world,cfg,rig=replace(s.rig,y=y,fuel=1,credits=credits,cargo=(quantity,0,0,0,0,0)))


def proof(name, initial, *, backend):
    states = {}
    rows = {}
    idle = dict(mode="idle",start=None,prefix="",remaining=0)
    def add(state, batch):
        key = dict(state=state_record(state),batch=batch)
        ident = digest(key)
        if ident not in rows:
            rows[ident] = dict(id=ident,key=key,edges=[])
            states[ident] = state
        return ident

    root = add(initial,idle)
    def edge(source, choice, target):
        rows[source]["edges"].append(dict(choice=choice,successor=target,dominated_by=None))

    def close(seq):
        return add(backend.step(initial,dict(type="moves",seq=seq))[0],idle)

    admitted = replace(initial,calls=initial.calls+1,invalid_streak=0)
    for d in "DLRU":
        moved, _, refused = backend.primitive_step(admitted,d)
        if refused or moved.outcome != "running":
            target = close(d)
        else:
            target = add(moved,dict(mode="open",start=state_record(initial),prefix=d,remaining=63))
            edge(target,dict(kind="close"),close(d))
            for second in "DLRU":
                _, _, stop = backend.primitive_step(moved,second)
                assert stop is not None  # only one unit of fuel at the root
                edge(target,dict(kind="extend",dir=second),close(d+second))
        edge(root,dict(kind="extend",dir=d),target)
    actions = [dict(type="end_run")] + [dict(type="jettison",items={"h":k}) for k in range(1,initial.rig.cargo[0]+1)]
    for action in actions:
        terminal, reply = backend.step(initial,action)
        assert reply["ok"] and terminal.outcome != "running"
        edge(root,dict(kind="act",action=action),add(terminal,idle))
    for row in rows.values():
        row["edges"].sort(key=lambda e:canon(e["choice"]))
    table = dict(fixture=name,initial_state_hash=state_hash(initial),root=root,rows=[rows[k] for k in sorted(rows)])
    arrived = [s for s in states.values() if s.outcome=="arrived"]
    report = dict(fixture=name,initial_state_hash=state_hash(initial),config_hash=digest(asdict(initial.config)),
        code_hash=sha256(Path(__file__).read_bytes()).hexdigest(),status="OPTIMAL" if arrived else "NO_ARRIVAL",
        optimum=max((s.rig.credits for s in arrived),default=None),witness_actions=[dict(type="moves",seq="D")] if arrived else None,
        labels_sha=digest(table),unique_labels=len(rows),expanded_labels=sum(bool(r["edges"]) for r in rows.values()),
        successor_count=sum(len(r["edges"]) for r in rows.values()),cpu_s=0,cap_reason=None)
    return table,report


def main():
    objects,controls = {},[]
    # Cap, idle quantities and open closure have independent negative examples.
    for name,y,qty,credits in (("one-step",4,2,5),("zero-arrival",4,0,0),("short-fuel",3,0,0),
                               ("one-chunk",4,1,7),("short-cargo",3,2,5)):
        table,report = proof(name,opening(y,qty,credits),backend=engine)
        objects[digest(table)] = table
        objects[digest(report)] = report
        controls.append(dict(fixture=name,exact_digest=digest(report),arrived=report["status"]=="OPTIMAL",
                             optimum=report["optimum"],agrees=True))
    first = objects[controls[0]["exact_digest"]]
    unknown = dict(first,status="UNKNOWN",witness_actions=None,optimum=None,labels_sha=None,cap_reason="label_cap",
                   expanded_labels=0,unique_labels=1,successor_count=0)
    objects[digest(unknown)] = unknown
    objects[digest(controls)] = controls
    invalid = [dict(reason="omitted_quantity",choice=dict(kind="act",action=dict(type="jettison",items={"h":1})),mode="idle",mutation="remove"),
               dict(reason="omitted_open_edge",choice=dict(kind="close"),mode="open",mutation="remove"),
               dict(reason="invalid_dominance",choice=dict(kind="extend",dir="D"),mode="idle",mutation="dominate_by_root")]
    (DATA/"exact_evidence.json").write_bytes(canon(dict(objects=objects,brute_force_sha=digest(controls),
        unknown_sha=digest(unknown),mutations=invalid))+b"\n")


if __name__ == "__main__":
    main()
