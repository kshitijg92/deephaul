"""Trusted diagnostic grants, observation-only controls and FRP strength measurements."""
from collections import Counter
from fractions import Fraction
from math import inf, isfinite, sqrt

import numpy as np

from deephaul.core import engine
from deephaul.core.canon import canon, strict_loads
from deephaul.core.hashing import state_hash
from deephaul.core.wire import knowledge_view_equal
from deephaul.harness.bundle import bundle_digest, check_import_closure
from deephaul.harness.sandbox import PolicySandbox
from deephaul.schemas.validate import validate
from deephaul.tools.seedsets import VARIANTS, digest, publish_summaries, save

PROJECTIONS = {"rules":("expert",("rules",)), "rules+hazards":("expert",("rules","hazards")),
               "map":("frp",("map","hazards")), "singleton":("frp",("rules","hazards","map"))}


def injector(root, row, bundle, rpc, *, start, evidence):
    """Bind only to this exact registered start and deployment; retain actual read order."""
    validate("job_row",row)
    validate("rpc_episode_start_request",dict(jsonrpc="2.0",id=1,method="episode.start",params=start))
    if set(start)!={"run_id","job_id","seed_ref","config","agent"}:
        raise ValueError("unexpected diagnostic start fields")
    grant = row["grant"]
    if grant["kind"]!="diagnostic":
        raise ValueError("diagnostic grant required")
    base, what = PROJECTIONS[grant["projection"]]
    deployed = bundle_digest(bundle/"submission")
    if (row["agent"]["base"]!=base or row["agent"]["oracle"]!=grant["projection"]
        or grant["bundle_sha"]!=deployed or any(start[k]!=row[k] for k in ("config","agent","seed_ref","job_id"))
        or start["run_id"]!=root.name or row["agent_tag"]!="sha256:"+digest(canon(row["agent"]))):
        raise ValueError("diagnostic grant differs from launcher")
    def read(episode_id):
        # An idempotent start binds the opaque ID to the actual registration.
        result = rpc("episode.start", start)
        if result["episode_id"]!=episode_id or result["observation"]["variant"]!=row["config"]["variant"]:
            raise ValueError("diagnostic episode mismatch")
        args = dict(episode_id=episode_id)
        initial = rpc("harness.state_hash",args)["hash"]
        value = rpc("harness.reveal_truth",dict(args,what=list(what)))
        validate("rpc_harness_reveal_truth_result",dict(jsonrpc="2.0",id=1,result=value))
        if set(value)!=set(what) or rpc("harness.state_hash",args)["hash"]!=initial:
            raise ValueError("wrong diagnostic projection or changed state")
        sha = digest(canon(value))
        data = dict(job_id=row["job_id"],bundle_sha=deployed,projection=grant["projection"],
                    reads=[dict(state_hash=initial,what=list(what),result_sha=sha)],init_sha=sha)
        validate("grant_evidence",data)
        evidence["grant/"+row["job_id"]] = save(root,data)
        return value
    return read


def public_equivalence(a, b, target):
    if (engine.observe(a)!=engine.observe(b) or
        not knowledge_view_equal(engine.knowledge_view(a),engine.knowledge_view(b))):
        raise ValueError("counterfactual changed public history")
    action = dict(type="move_to",x=target[0],y=target[1])
    if engine.step(a,action)[1]!=engine.step(b,action)[1]:
        raise ValueError("counterfactual changed preview")


def sandbox_history(bundle, info, histories):
    """Replay two independently rendered histories in independent real H3 processes."""
    if set(info) & {"oracle","seed","seed_ref","baseline_rng_state"} or len(histories)!=2:
        raise ValueError("ordinary FRP histories required")
    check_import_closure(bundle,frp=True)
    traces = []
    for history in histories:
        trace = []
        with PolicySandbox(bundle) as policy:
            if policy.request("reset",dict(info=info)).frame["error"] is not None:
                raise ValueError("sandbox reset failed")
            for obs in history:
                reply = policy.request("act",dict(obs=obs)).frame
                if reply["error"] is not None:
                    raise ValueError("sandbox action failed")
                trace.append(reply["result"])
        traces.append(trace)
    if not traces[0] or canon(histories[0])!=canon(histories[1]) or traces[0]!=traces[1]:
        raise ValueError("action differs at identical public history")
    return traces[0]


def sampler_control(samples, probabilities, *, valid):
    """Count complete conditioned samples, including categories with zero observations."""
    if any(p<0 or p>1 for p in probabilities.values()) or abs(sum(probabilities.values())-1)>1e-12:
        raise ValueError("incomplete exact posterior")
    counts = Counter()
    for sample in samples:
        if not valid(sample) or sample not in probabilities or probabilities[sample]==0:
            raise ValueError("completion contradicts observation or geometry")
        counts[sample] += 1
    n = counts.total()
    if n<100_000:
        raise ValueError("insufficient conditional samples")
    observed = {k:counts[k]/n for k in probabilities}
    return dict(samples=n,observed=observed,
                passed=all(abs(observed[k]-p)<=max(.01,5*sqrt(p*(1-p)/n)) for k,p in probabilities.items()))


def fusion_control(choose):
    """The controller sees only the identical blind history or an observed sensor result."""
    results, blind_actions = [], []
    for panel in ((0,1),(1,0)):
        values = []
        for sensor in (False, True):
            choices = [choose(("sensor",t) if sensor else (), panel) for t in panel]
            if not sensor and choices[0]!=choices[1] or any(c not in (0,1) for c in choices):
                raise ValueError("strategy fusion")
            if not sensor:
                blind_actions.append(choices[0])
            values.append(sum(100*(a==t) for a,t in zip(choices,panel))/2 - 10*sensor)
        results.append(values)
    if results != [[50,90],[50,90]] or len(set(blind_actions))!=1:
        raise ValueError("wrong blind/sensed values")
    return results[0]


def _percentile(values, probability):
    position = (len(values)-1)*probability
    i = int(position)
    if i==position or values[i]==values[i+1]:
        return values[i]
    if values[i+1]==inf:
        return inf
    return values[i]+(position-i)*(values[i+1]-values[i])


def _wire(x):
    return None if x is None else "+inf" if x==inf else float(x)


def _ratio(a,b):
    return Fraction(a,b) if b else inf if a else None


def paired_ratio(numerators, denominators, weights):
    # Python integers keep the comparisons exact, including threshold ties.
    nums = [int(v) for v in numerators]
    dens = [int(v) for v in denominators]
    pairs = [(_ratio(int(a),int(b))) for a,b in zip(weights @ np.array(nums,dtype=object),
                                                     weights @ np.array(dens,dtype=object),strict=True)]
    undefined = pairs.count(None)
    interval = None if undefined else [_percentile(sorted(pairs),q) for q in (Fraction(1,40),Fraction(39,40))]
    point = _ratio(sum(nums),sum(dens))
    return dict(point=_wire(point), interval=None if interval is None else list(map(_wire,interval)),
                undefined=undefined, infinite=pairs.count(inf)), interval


def calibration(records):
    """Withheld binary predictions, grouped by event and scanner tier where relevant."""
    groups = {}
    for case in records:
        kind = case["event"]
        if kind not in ("terrain","ore","interval","reading","clean","gas","cave","arrival"):
            raise ValueError("unknown calibration observation")
        if kind=="reading":
            tier = case["tier"]
            if type(tier) is not int or not 0<=tier<=4:
                raise ValueError("invalid scanner tier")
            kind = f"reading/{tier}"
        p, actual = case["predicted"],case["actual"]
        if not 0<=p<=1 or not isfinite(p) or type(actual) is not bool:
            raise ValueError("invalid calibration event")
        n, forecasts, hits, brier = groups.get(kind,(0,0,0,0))
        groups[kind] = (n+1,forecasts+p,hits+actual,brier+(p-actual)**2)
    return {kind:dict(n=n,predicted=float(p/n),observed=hits/n,brier=float(brier/n))
            for kind,(n,p,hits,brier) in sorted(groups.items())}


def diagnostics(metrics):
    rows = [call["reported"] for m in metrics for call in m["calls"] if call["reported"] is not None]
    if not rows:
        raise ValueError("missing FRP diagnostics")
    proposals = sum(r["proposals"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    return dict(calls=len(rows),acceptance_rate=accepted/proposals if proposals else None,
                rebuilds_per_call=sum(r["rebuilds"] for r in rows)/len(rows),mean_ess=float(sum(r["ess"] for r in rows)/len(rows)),
                proposals=proposals,accepted=accepted,
                min_distinct=min(r["completions"] for r in rows),rebuilds=sum(r["rebuilds"] for r in rows),
                guard_hits=sum(r["guard_hits"] for r in rows))


def strength(panel, *, calibration_rows, metrics):
    """Ordered dev 64–127 on the common post-polish snapshot, both variants."""
    if [r["seed"] for r in panel]!=list(range(64,128)):
        raise ValueError("strength requires dev seeds 64–127 in order")
    indices = np.random.default_rng(0).integers(0,64,size=(10000,64))
    weights = np.array([np.bincount(row,minlength=64) for row in indices],dtype=np.int16)
    variants, measurable = {}, True
    for v in VARIANTS:
        actual = [r[v] for r in panel]
        ref = [r["h_ref"] for r in panel]
        if any(type(h) is not int or h<0 for h in [*ref,*(r[k] for r in actual for k in ("frp","true","expert","cadence"))]):
            raise ValueError("invalid strength Haul")
        capacity = [_wire(_ratio(r["true"],h)) for r,h in zip(actual,ref)]
        if any(max(r[k] for k in ("true","frp","expert","cadence"))>h for r,h in zip(actual,ref)):
            raise ValueError("reference revision required before strength")
        frp = [r["frp"] for r in actual]
        expert = [r["expert"] for r in actual]
        cadence = [r["cadence"] for r in actual]
        b, _ = paired_ratio(frp,expert,weights)
        c, ci = paired_ratio(frp,cadence,weights)
        measurable &= all(ref) and bool(sum(expert)) and bool(sum(cadence)) and ci is not None
        variants[v] = dict(capacity=capacity,capacity_pass=all(h and 100*r["true"]>=97*h for r,h in zip(actual,ref)),
                           expert=b,expert_pass=bool(sum(expert) and sum(frp)>sum(expert)),cadence=c,
                           cadence_pass=bool(sum(frp)>sum(cadence) and ci and ci[0]>1))
    return dict(measurable=bool(measurable),variants=variants,calibration=calibration(calibration_rows),
                diagnostics=diagnostics(metrics))


def publish_strength(root, panel, *, calibration_rows, metrics, offline_controls):
    return publish_summaries(root,strength=strength(panel,calibration_rows=calibration_rows,metrics=metrics),
                             frp_offline_controls=offline_controls)


def measured_strength(session, snapshot, assignments, *, calibration_rows, offline_controls):
    """Join the preregistered candidate/ablation job IDs to post-polish evidence."""
    from deephaul.tools.seedsets import records, run
    panel, metrics, seen = [], [], set()
    slots = [f"dev:{n:03d}" for n in range(64,128)]
    if set(assignments)!=set(slots):
        raise ValueError("strength schedule differs from dev checking set")
    freeze = digest(canon([[slot,snapshot["rows"][int(slot[4:])]["h_ref"]] for slot in slots]))
    for number,slot in enumerate(slots,64):
        row = snapshot["rows"][number]
        if row["logical_ref"]!=slot or row["ref_frozen_hash"]!=freeze:
            raise ValueError("mixed reference snapshots")
        point = dict(seed=number,h_ref=row["h_ref"])
        for v in VARIANTS:
            selection = assignments[slot][v]
            if set(selection)!={"frp","true","expert","cadence"}:
                raise ValueError("incomplete strength comparison")
            scores = {}
            for role,job_id in selection.items():
                job = session.registered[job_id]
                agent = job["agent"]
                kind = {"frp":"frp","true":"diagnostic","expert":"script","cadence":"frp"}[role]
                if (job_id in seen or job["seed_ref"]!=slot or agent["kind"]!=kind
                    or job["config"]["mode"]!="haul" or job["config"]["variant"]!=v
                    or role=="true" and (agent["base"],agent["oracle"])!=("frp","singleton")
                    or role=="expert" and agent["name"]!="expert"):
                    raise ValueError("strength job identity mismatch")
                seen.add(job_id)
                entry = session.logs[job_id]
                report = run.document(session.root,session.files["validation/"+job_id])
                if not report["ok"] or report["status"]!="valid_final" or report["log"]!=entry["log"]:
                    raise ValueError("unvalidated strength episode")
                scores[role] = records(session.root,entry)[-1]["haul"]
                if role=="frp":
                    metric = session.files["metrics/"+job_id]
                    if metric["sha256"]!=entry["metrics_sha"]:
                        raise ValueError("strength metrics mismatch")
                    metrics.append(run.document(session.root,metric))
            point[v] = scores
        panel.append(point)
    session.files.update(publish_strength(session.root,panel,calibration_rows=calibration_rows,
                                          metrics=metrics,offline_controls=offline_controls))
    return session.files["strength"]
