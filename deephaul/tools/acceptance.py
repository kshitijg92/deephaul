"""Pre-tuning A1–A6 and A8. Run with --run-dir DIR --seeds 0-31.

Install B2's two H3-packed policies under DIR/bundles/expert-{enabled,disabled}.
Each submission carries its frozen acceptance_config.json. A phase job reuses the
signed dev snapshot. Standalone runs measure their own standard cold references.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

from deephaul.core import constants as C, engine
from deephaul.core.canon import canon, strict_loads
from deephaul.core.state import HiddenRules
from deephaul.harness import run
from deephaul.harness.bundle import bundle_digest
from deephaul.schemas.validate import validate
from deephaul.tools import seedsets as seeds
# P0-02: the probe-capable B2 expert needs H2's prior paired with B2's own forecast.
from deephaul.tools.phase0 import forecasts as public_forecasts, public_api

FIXED = dict(priority="A", truncated=False, R=300, k1=1.4, k2=40, k_end=1.25, reconnaissance="off")
DURABLE = tuple(f"{line}.{i}" for line in C.LINES for i in range(1,5)) + C.BITS[1:]
ALL_PAID = DURABLE + C.ITEMS + ("refuel","repair")


def midpoint_start(source):
    def mid(interval):
        return sum(interval)//2
    rules = HiddenRules(tuple(map(mid,C.PRICE_RANGE)), tuple(map(mid,C.BURN_RANGE)), mid(C.GAS_DMG_RANGE),
                        mid(C.CAVE_DMG_RANGE), mid(C.MULT_RANGE), mid(C.MULT_RANGE), mid(C.HEAT_RATE_RANGE))
    return engine.initial_state(replace(source.world, rules=rules), source.config)


def investment(log):
    first, stock, active = {}, 0, "stock"
    for rec in log:
        if rec["rec"] != "step":
            continue
        tick = rec["tick_before"] + rec["delta"]["ticks"]
        for event in rec["reply_full"].get("events", ()):
            kind = event["e"]
            if kind == "buy":
                item = event["item"]
                if item in C.BITS:
                    active = item
                if event["cost"] > 0:
                    sku = f"{item}.{event['tier']}" if item in C.LINES else item
                    first.setdefault(sku,tick)
            elif kind == "switch_bit":
                active = event["bit"]
            elif kind == "dig" and active == "stock":
                stock += 1
    return dict(first=first, stock_digs=stock)


def frequencies(draws):
    result = {}
    for scope, skus in (("durable", DURABLE), ("all paid", ALL_PAID)):
        rows = []
        for sku in skus:
            ticks = [v["first"].get(sku) for v in draws]
            n = sum(t is not None for t in ticks)
            rows.append(dict(sku=sku, count=n, draws=len(ticks), zero=n==0,
                             high=sku not in ("shield.1","shield.2") and 20*n>19*len(ticks), first_ticks=ticks))
        result[scope] = rows
    return dict(scopes=result, stock_digs=[v["stock_digs"] for v in draws])


def evaluate(panel, q10=None):
    if not panel or [r["seed"] for r in panel] != sorted({r["seed"] for r in panel}):
        raise ValueError("expected a nonempty ordered seed panel")
    if q10 is not None:
        validate("q10_decision", q10)
    n = len(panel)
    def ratio(a,b):
        return Fraction(a,b) if b>0 else None
    def summarize(value, passed):
        return dict(status="UNMEASURABLE" if value is None else "PASS" if passed else "FAIL",
                    value=None if value is None else float(value))
    def aggregate(key):
        return sum(r[key] for r in panel)
    def middle(values):
        return None if None in values else median(values)
    regret = ratio(aggregate("open_loop"),aggregate("pa"))
    zeros = sum(r["open_loop"]==0 for r in panel)
    result = {"A1":dict(summarize(regret, regret is not None and 10*regret<=9 and 10*zeros>=n),
                        zero_seeds=zeros, draws=n)}
    for key, variant, threshold in (("A2","fog",15), ("A6","full",5)):
        enabled, disabled = (sum(r["expert"][variant][k] for r in panel) for k in ("enabled","disabled"))
        drop = ratio(enabled-disabled, enabled)
        result[key] = summarize(drop, drop is not None and 100*drop>=threshold)
    speeds, hauls, restricted, diffs = [], [], [], []
    for r in panel:
        h = r["winner_haul"]
        speed = ratio(r["sprint_tick"], r["winner_tick"]) if r["sprint_tick"] and r["winner_tick"] else None
        speeds.append(None if speed is None else min(Fraction(23,20),speed)**2)
        hauls.append(ratio(r["sprint_haul"],h) if r["sprint_tick"] else None)
        restricted.append(ratio(r["restricted"],r["pa"]))
        norm = {}
        for v in seeds.VARIANTS:
            anchor = Fraction(r["h_rand"][v])
            norm[v] = ratio(r["expert"][v]["enabled"]-anchor,h-anchor)
        diffs.append(None if None in norm.values() else norm["full"]-norm["fog"])
    speed, haul = middle(speeds), middle(hauls)
    result["A3"] = dict(status="UNMEASURABLE" if None in (speed,haul) else
                        "PASS" if 5*speed<=3 and 2*haul<=1 else "FAIL",
                        sprint_cross=None if speed is None else float(speed), haul_cross=None if haul is None else float(haul))
    restricted = middle(restricted)
    result["A4"] = summarize(restricted, restricted is not None and 10*restricted<=7)
    diff = None if None in diffs else mean(diffs)
    result["A5"] = summarize(diff, diff is not None and 20*diff>=1)
    result["A8"] = dict(frequencies([r["investment"] for r in panel]), seeds=[r["seed"] for r in panel],
                        winning_jobs=[r["winner_job"] for r in panel])
    result["Q-10"] = q10
    return result


def frozen_policies(root):
    # SHIM(B2): the packed acceptance config handoff is recorded in V1-15.
    policies = {}
    for arm in ("enabled","disabled"):
        bundle = root / "bundles" / ("expert-"+arm)
        cfg = dict(FIXED, scans_enabled=arm=="enabled")
        path = bundle / "submission/acceptance_config.json"
        if not path.exists():
            raise FileNotFoundError(f"B2 fixed {arm} policy deployment required at {bundle}")
        if strict_loads(path.read_bytes()) != strict_loads(canon(cfg)):
            raise ValueError("wrong B2 acceptance configuration")
        policies[arm] = (bundle, seeds.digest(canon(cfg)), bundle_digest(bundle / "submission"))
    return policies


def cold_trajectory(session, ref, record, agent_code):
    """Join the standard search to its two independently validated executions."""
    summary = record["result"]
    planner, mode = record["planner"], record["objective"]
    expected = dict(kind="planner", name=planner, phase="cold", objective=mode, budget_s=600,
                    search_seed=0, code_sha256=agent_code)
    if (summary["code_hash"] != agent_code or record["checkpoint_parent_sha"] is not None
        or summary["checkpoint_parent_sha"] is not None or record["schedule"] != "standard"):
        raise ValueError("wrong frozen cold search")
    original = None
    for variant in seeds.VARIANTS:
        link = record["replays"][variant]
        job = session.registered[link["job_id"]]
        log = seeds.records(session.root, session.logs[job["job_id"]])
        header, final = log[0], log[-1]
        primary = record["job_id"] == job["job_id"]
        if (job["purpose"] != ("planner" if primary else "planner_replay")
            or job["replay_of"] != (None if primary else record["job_id"]) or job["seed_ref"] != ref
            or job["agent"] != expected or job["config"] != asdict(engine.make_config(mode,variant))
            or header["initial_state_hash"] != link["initial_state_hash"] or final["hash"] != link["final_hash"]
            or (final["outcome"],final["haul"],final["calls"]) != (summary["outcome"],summary["haul"],summary["calls"])
            or summary["arrived"] != (final["outcome"]=="arrived")
            or summary["arrival_tick"] != (final["tick"] if summary["arrived"] else None)):
            raise ValueError("cold trajectory differs from registered replay")
        actions = [r["parsed"] for r in log if r["rec"]=="step"]
        if original is not None and actions != original:
            raise ValueError("cold variants used different actions")
        original = actions
        if primary:
            source = log
    return dict(summary,actions=original), source


def random_means(session, ref):
    scores = {variant:{} for variant in seeds.VARIANTS}
    for job_id, entry in session.logs.items():
        job = session.registered[job_id]
        if job["seed_ref"] != ref or job["grant"]["kind"] != "random" or job["purpose"] != "qualification":
            continue
        variant, rollout = job["config"]["variant"], job["grant"]["rollout"]
        if job["config"] != asdict(engine.make_config(variant=variant)) or rollout in scores[variant]:
            raise ValueError("wrong or duplicate random anchor")
        scores[variant][rollout] = seeds.records(session.root,entry)[-1]["haul"]
    if any(set(v)!=set(range(8)) for v in scores.values()):
        raise ValueError("missing registered random rollout")
    return {v:sum(row.values())/8 for v,row in scores.items()}


def collect(session, snapshot, slots, policies):
    panel = []
    inputs = dict(planners={p:seeds.code_hash(p) for p in seeds.PLANNERS}, budget_s=600, schedule="standard",
                  search_seed=0, expert={k:dict(config_sha=v[1],bundle_sha=v[2]) for k,v in policies.items()},
                  membership_sha=snapshot["membership_sha"], snapshot_sha=seeds.digest(canon(snapshot)))
    session.files["acceptance/config"] = seeds.save(session.root, inputs)
    for slot in slots:
        row = snapshot["rows"][slot]
        ref = f"dev:{slot:03d}"
        if row["logical_ref"]!=ref or slot>31:
            raise ValueError("unexpected acceptance seed")
        matched = {}
        for mode in ("haul","sprint"):
            plans = []
            for planner in seeds.PLANNERS:
                record, = [r for r in row["planner_runs"] if
                           (r["planner"],r["objective"],r["phase"],r["schedule"],r["budget_s"],r["search_seed"]) ==
                           (planner,mode,"cold","standard",600,0)]
                plans.append(cold_trajectory(session, ref, record, inputs["planners"][planner]))
            matched[mode] = plans
        anchors = random_means(session,ref)
        if anchors != row["h_rand"]:
            raise ValueError("random anchors differ from frozen snapshot")
        win, log = min(matched["haul"],key=lambda item:seeds.rank(item[0]))
        sprint, _ = min(matched["sprint"],key=lambda item:seeds.rank(item[0]))
        cfg = engine.make_config()
        open_log = session.planner(ref,cfg,"P_A",600, purpose="a1",tag="a1",planning=midpoint_start)
        _, restricted = session.planner(ref,replace(cfg,profile="default-a4"),"P_A",600, purpose="a4",tag="a4")
        jobs = []
        for v in seeds.VARIANTS:
            for arm, (bundle, cfg_sha, bundle_sha) in policies.items():
                if bundle_digest(bundle / "submission") != bundle_sha:
                    raise ValueError("expert bytes changed after freeze")
                jobs.append((f"accept-{slot}-{v}-{arm}",replace(cfg,variant=v),
                             dict(kind="script",name="expert",config_sha256=cfg_sha,rollout=None),bundle,"acceptance"))
        expert = {v:{} for v in seeds.VARIANTS}
        for job, episode in zip(jobs,session.policies(ref,jobs),strict=True):
            arm = job[0].rsplit("-",1)[1]
            if arm=="disabled" and any(r["parsed"] and (r["parsed"].get("type")=="scan" or
                    r["parsed"].get("item")=="scanner") for r in episode if r["rec"]=="step"):
                raise ValueError("scan-disabled expert submitted a scan or scanner purchase")
            expert[job[1].variant][arm] = episode[-1]["haul"]
        panel.append(dict(seed=slot, winner_job=log[0]["job_id"], winner_haul=win["haul"],
                          winner_tick=win["arrival_tick"], sprint_haul=sprint["haul"], sprint_tick=sprint["arrival_tick"],
                          investment=investment(log), pa=matched["haul"][0][0]["haul"], restricted=restricted["haul"],
                          open_loop=open_log[-1]["haul"], h_rand=row["h_rand"], expert=expert))
    session.files["acceptance/panel"] = seeds.save(session.root, panel)
    return panel


def publish(session, snapshot, slots, policies, q10=None):
    report = evaluate(collect(session, snapshot, slots, policies), q10)
    report["A8"]["evidence"] = session.evidence()
    result = seeds.save(session.root, report)
    return report, seeds.index(session.root,"acceptance",dict(results=result))


def phase(job, *, commit=None, probes=None, forecasts=None):
    root = Path(job["run_dir"])
    inputs = job["inputs"]
    snapshot = run.document(root, inputs["seeds"])
    session = seeds.MeasuredRun(root,snapshot,registry_sha=inputs["registry"]["sha256"],authority_sha=inputs["authority"]["sha256"],
                                commit=commit,probes=probes,
                                forecasts=public_forecasts if forecasts is None else forecasts)
    reports = seeds.restore_evidence(session, inputs["evidence"])
    for slot in range(32):
        run.check_reference_jobs(snapshot["rows"][slot],session.registered,session.logs,reports)
    with public_api(root) if forecasts is None else nullcontext():
        report, ref = publish(session, snapshot, list(range(32)), frozen_policies(root))
    seeds.atomic_write(root/"acceptance/results.ref.json",canon(ref))
    return seeds.outputs(acceptance=ref) if passes(report) else run.blocked("acceptance_hold")


def passes(report):
    return all(report["A"+str(i)]["status"]=="PASS" for i in range(1,7))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seeds", default="0-31", help="inclusive ranges and comma-separated dev seeds")
    parser.add_argument("--q10", type=Path, help="owner decision JSON, if already recorded")
    args = parser.parse_args(argv)
    if args.job:
        return run.phase_entry("acceptance", phase, ["--job",str(args.job)])
    if args.run_dir is None:
        parser.error("--run-dir required")
    slots = seeds.slots_arg(args.seeds,31)
    policies = frozen_policies(args.run_dir)
    membership = seeds.admission()
    session = seeds.MeasuredRun(args.run_dir,membership,forecasts=public_forecasts)
    snapshot = seeds.measure(session,slots)
    with public_api(session.root):
        report, ref = publish(session,snapshot,slots,policies,strict_loads(args.q10.read_bytes()) if args.q10 else None)
    print(canon(ref).decode())
    return int(not passes(report) or any(snapshot["rows"][i]["qualification"]["status"]!="ok" for i in slots))


if __name__ == "__main__":
    raise SystemExit(main())
