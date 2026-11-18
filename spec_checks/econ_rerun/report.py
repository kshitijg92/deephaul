"""Replay the archived winning plans and observe paid inputs at committed trips."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parents[1] / "docs/econ/v02/spec_checks/econ_rerun"
DURABLE = tuple(f"{line}.{tier}" for line in ("tank", "hull", "hold", "shield", "scanner")
                for tier in range(1, 5)) + ("comb", "punch", "auger")
ALL_PAID = DURABLE + ("fuel_cell", "repair_kit", "charge", "recall", "refuel", "repair")


def frequencies(first_ticks, *, a8=False):
    scopes = {}
    for scope, skus in (("durable", DURABLE), ("all paid", ALL_PAID)):
        rows = []
        for sku in skus:
            ticks = [draw.get(sku) for draw in first_ticks]
            count = sum(t is not None for t in ticks)
            rows.append(dict(sku=sku, count=count, draws=len(ticks), zero=count == 0,
                             high=sku not in ("shield.1", "shield.2") and 20 * count > 19 * len(ticks)))
            if a8:
                rows[-1]["first_ticks"] = ticks
        scopes[scope] = rows
    return scopes


def first_buys(steps):
    ticks = {}
    for step in steps:
        for event in step["reply_full"].get("events", []):
            if event["e"] == "buy" and event["cost"] > 0:
                sku = event["item"]
                if sku in ("tank", "hull", "hold", "shield", "scanner"):
                    sku += "." + str(event["tier"])
                if sku in ALL_PAID:
                    ticks.setdefault(sku, step["observation"]["status"]["tick"])
    return ticks


def a8_report(pairs):
    """Input is one validated unrestricted standard Haul log per planner and dev seed."""
    ticks, stock_dig, winners = [], [], []
    if len(pairs) != 32:
        raise ValueError("A8 requires all 32 dev pairs")
    for seed, pair in enumerate(pairs):
        def rank(planner):
            log = pair[planner]
            if log[0]["seed_ref"] != f"dev:{seed:03d}" or log[-1]["rec"] != "final":
                raise ValueError("unexpected A8 trajectory")
            end = log[-1]
            actions = [r["parsed"] for r in log if r["rec"] == "step"]
            encoded = json.dumps(actions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            return (end["outcome"] != "arrived", -end["haul"], end["tick"], end["calls"], encoded)
        planner = min(("P_A", "P_B"), key=rank)
        log = pair[planner]
        winners.append(log[0]["job_id"])
        steps = [r for r in log if r["rec"] == "step"]
        ticks.append(first_buys(steps))
        active = log[0]["initial_observation"]["status"]["bits"]["active"]
        used = False
        for r in steps:
            used |= active == "stock" and any(e["e"] == "dig" for e in r["reply_full"].get("events", []))
            active = r["observation"]["status"]["bits"]["active"]
        stock_dig.append(used)
    return dict(winners=winners, stock_dig=stock_dig, scopes=frequencies(ticks, a8=True))

def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(FROZEN))
    import economy_model_v02 as model

    original_finish = model.finish
    source = (FROZEN / "economy_results.json").read_bytes()
    archive = json.loads(source)
    ledger = dict(source_sha=sha256(source).hexdigest(), provisional_scope="durable",
                  bit_witnesses=archive["witnesses"], variants={})
    class Observed(model.Sim):
        def purchase_inputs(self, cells, kits, recall):
            for sku, used in (("fuel_cell", cells), ("repair_kit", kits), ("recall", recall),
                              ("refuel", self.fuel < self.v("tank")), ("repair", self.hp < self.v("hull"))):
                if used:
                    self.paid_inputs.append(sku)

        def do_trip(self, trip):
            self.purchase_inputs(trip[8], trip[9], trip[10])
            return super().do_trip(trip)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.paid_inputs = []

    def finish(sim, budget, **kwargs):
        result = original_finish(sim, budget, **kwargs)
        if kwargs.get("commit") and result is not None:
            sim.purchase_inputs(result[5], result[6], False)
        return result

    with patch.object(model, "Sim", Observed), patch.object(model, "finish", finish):
        for variant, key in (("fog", "draws"), ("full", "full_draws")):
            winners = []
            for row in archive[key]["rows"]:
                sim, tick, haul, _ = model.run(*model.rules(row["seed"]), model.Plan(**row["plan"]),
                                               fog=variant == "fog")
                assert (tick, haul) == (row["tick"], row["haul"])
                paid = list(sim.paid_inputs)
                for sku, _, _ in sim.purchases:
                    if sku.startswith("bit:"):
                        paid.append(dict(zip(model.PAID_BITS, DURABLE[-3:]))[sku[4:]])
                    else:
                        paid.append(sku[:-1] + "." + sku[-1])
                winners.append(dict(seed=row["seed"], arrived=not bool(sim.fail), haul=haul, tick=tick,
                                    paid=paid, stock_dig="stock" in row["used"]))
            ledger["variants"][variant] = dict(winners=winners, stock_dig_draws=sum(r["stock_dig"] for r in winners),
                scopes=frequencies([dict.fromkeys(r["paid"], True) for r in winners]))
    (HERE / "ledger.json").write_text(json.dumps(ledger, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
