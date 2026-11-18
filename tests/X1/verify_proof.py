"""Check an X1 closure independently, using public E1 calls and the macro kernel."""
from dataclasses import replace
from hashlib import sha256
from itertools import product

from deephaul.core import constants as C, engine
from deephaul.core.hashing import canon, state_hash, state_record
from deephaul.core.macros import execute

IDLE = {"mode": "idle", "start": None, "prefix": "", "remaining": 0}


def digest(obj):
    return sha256(canon(obj)).hexdigest()


def nonmovement(s):
    p, rig = C.profile(s.config.profile), s.rig
    shop = rig.y == 0 and p.base_x[0] <= rig.x <= p.base_x[1]
    yield {"type": "end_run"}
    yield {"type": "scan"}
    if shop:
        for item in (*C.LINES, *C.BITS[1:]):
            yield {"type": "buy", "item": item}
        for bit in C.BITS:
            yield {"type": "switch_bit", "bit": bit}
        for item, limit in zip(C.ITEMS, p.item_max):
            for qty in range(1, limit + 1):
                yield {"type": "buy", "item": item, **({"qty": qty} if qty > 1 else {})}
        for i, (item, have) in enumerate((("refuel", rig.fuel), ("repair", rig.hull))):
            yield {"type": "buy", "item": item}
            for qty in range(1, p.tier_value[i][rig.tiers[i]] - have):
                yield {"type": "buy", "item": item, "qty": qty}
    for item, count in zip(C.ITEMS, rig.items):
        if count:
            if item == "charge":
                for direction in "DLRU":
                    yield {"type": "use", "item": item, "dir": direction}
            else:
                yield {"type": "use", "item": item}
    for counts in product(*(range(n + 1) for n in rig.cargo)):
        if any(counts):
            items = {g: n for g, n in zip(C.ORE_GLYPHS, counts) if n}
            yield {"type": "jettison", "items": items}
            if shop:
                yield {"type": "sell", **({"items": items} if counts != rig.cargo else {})}


def transitions(s, start, prefix):
    if s.outcome != "running":
        return
    if start is None:
        for a in nonmovement(s):
            after, reply = engine.step(s, a)
            if reply["ok"]:
                yield {"kind": "act", "action": a}, after, None, "", a
        start, counted = s, replace(s, calls=s.calls + 1, invalid_streak=0)
    else:
        a = {"type": "moves", "seq": prefix}
        after, reply = engine.step(start, a)
        assert reply["ok"]
        yield {"kind": "close"}, after, None, "", a
        counted = s
    for direction in "DLRU":
        choice = {"kind": "extend", "dir": direction}
        seq = prefix + direction
        after, _, stop, _ = execute(counted, direction, engine.primitive_step)
        if (stop is None and after.outcome == "running" and after.tick < after.config.tick_budget
                and s.config.action_set == "macro" and len(seq) < C.MOVES_MAX):
            yield choice, after, start, seq, None
        else:
            a = {"type": "moves", "seq": seq}
            after, reply = engine.step(start, a)
            assert reply["ok"]
            yield choice, after, None, "", a


def verify(opened, report, table):
    assert report["initial_state_hash"] == table["initial_state_hash"] == state_hash(opened)
    assert report["fixture"] == table["fixture"]
    rows = table["rows"]
    by_id = {row["id"]: row for row in rows}
    assert [r["id"] for r in rows] == sorted(by_id)
    assert table["root"] == digest(dict(batch=IDLE, state=state_record(opened)))
    assert report["unique_labels"] == len(rows)
    assert report["expanded_labels"] == sum(r["key"]["state"]["outcome"] == "running" for r in rows)
    assert report["successor_count"] == sum(len(r["edges"]) for r in rows)

    # Every exact incoming edge precedes its target: either a call or tick
    # advances, or an open batch closes at the same counters.
    def order(row):
        s = row["key"]["state"]
        return s["calls"], s["tick"], row["key"]["batch"]["mode"] == "idle"

    reached = {table["root"]: (opened, None, "", [])}
    best = witness = optimum = None
    for row in sorted(rows, key=order):
        s, start, prefix, path = reached[row["id"]]
        assert digest(row["key"]) == row["id"]
        if s.outcome == "arrived":
            h = engine.haul(s)
            rank = ((s.tick, -h) if s.config.mode == "sprint" else (-h, s.tick)) + (s.calls, canon(path))
            if best is None or rank < best:
                best, witness, optimum = rank, path, h
        edges = {canon(e["choice"]): e for e in row["edges"]}
        assert list(sorted(edges)) == [canon(e["choice"]) for e in row["edges"]]
        for choice, after, batch_start, seq, action in transitions(s, start, prefix):
            edge = edges.pop(canon(choice))
            record = state_record(after)
            batch = IDLE if batch_start is None else {
                "mode": "open", "start": state_record(batch_start), "prefix": seq, "remaining": 64 - len(seq)}
            actual = digest(dict(state=record, batch=batch))
            assert edge["successor"] == actual
            if edge["dominated_by"] is not None:
                kept = by_id[edge["dominated_by"]]["key"]
                assert kept["batch"] == batch == IDLE
                assert kept["state"]["calls"] < after.calls
                assert kept["state"] == record | {"calls": kept["state"]["calls"]}
                continue
            assert actual in by_id and order(row) < order(by_id[actual])
            actions = path if action is None else [*path, action]
            if actual not in reached or canon(actions) < canon(reached[actual][3]):
                reached[actual] = after, batch_start, seq, actions
        assert not edges
    assert reached.keys() == by_id.keys()
    assert report["optimum"] == optimum and report["witness_actions"] == witness
    assert report["status"] == ("OPTIMAL" if witness is not None else "NO_ARRIVAL")
