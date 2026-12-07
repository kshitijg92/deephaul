"""R2c measurement: FRP (fog), scripted expert (acceptance config, fog) and the FRP truth-injected
diagnostic, one in-process game per call, on the current engine with engine.make_config(variant="fog").

The harness alone reads the true map: for the truth-injected agent's labelled oracle projection, and
for reporting the province and refusal targets. The ordinary FRP gets only observations.

  python tests/B3/r2c_measure.py one AGENT SEED OUT.jsonl     # play one game, append one JSON row
  python tests/B3/r2c_measure.py table [--measure] OUT.jsonl  # summary (--measure: all 64 seeds required)
  python tests/B3/r2c_measure.py paired OLD.jsonl NEW.jsonl AGENT  # same agent, two runs, paired by seed

AGENT is frp, expert or frp_truth. policy_cpu is the CPU time inside the policy (reset and act for
the FRP; act, as b2_support.run_inprocess counts it, for the expert); process_cpu adds the engine. Seeds are limited to the R2c development range
17,000,000-17,000,999 and the measurement range 17,001,000-17,001,063.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DEV = range(17_000_000, 17_001_000)
MEASURE = range(17_001_000, 17_001_064)
AGENTS = ("frp", "expert", "frp_truth")
OFFSETS = {"D": (0, 1), "L": (-1, 0), "R": (1, 0), "U": (0, -1)}


def api_dir():
    """One dh_api build per run directory, shared by the per-game processes."""
    target = Path(os.environ.get("R2C_API") or Path(tempfile.mkdtemp(prefix="r2c_api_")) / "api")
    if not (target / "dh_api" / "public_rules.py").is_file():
        sys.path.insert(0, str(ROOT / "tests/B2"))
        import b2_support
        b2_support.build_api(target)
    return target


def oracle_projection(state):
    """Truth-injected diagnostic only: the true map, hazards and hidden rules (mode 'singleton')."""
    from deephaul.core import constants as C
    w = state.world
    rules = asdict(w.rules)
    rules.update(price=dict(zip(C.ORE_GLYPHS, w.rules.price)), burn=dict(zip(C.TERRAIN_GLYPHS[2:8], w.rules.burn)))

    def sparse(grid, decode):
        return [[int(x), int(y), decode(grid[y, x])] for y, x in zip(*grid.nonzero())]
    terrain = ["".join(C.TERRAIN_GLYPHS[t] for t in row) for row in w.terrain0]
    return dict(map=dict(terrain=terrain, ores=sparse(w.ore0, lambda t: C.ORE_GLYPHS[t - 1]),
                         veins=sparse(w.vein_id0, int)),
                hazards=sparse(w.hazard0, lambda t: ("gas", "unstable")[t - 1]), rules=rules)


def play(agent, seed):
    if seed not in DEV and seed not in MEASURE:
        raise ValueError(f"seed {seed} is outside the R2c development and measurement ranges")
    api = api_dir()
    sys.path[:0] = [str(ROOT), str(ROOT / "tests/B2")]
    import b2_support as S
    from deephaul.core import engine
    from deephaul.core.wire import enrich_observation, public_reply
    state = engine.reset(seed, engine.make_config(variant="fog"))
    world = state.world
    row = dict(agent=agent, seed=seed, vent=int(world.vein_id0.max()) == 13,
               rules_version=state.config.rules_version, variant=state.config.variant, **provenance())
    refusals = {}
    if agent == "expert":
        # The scripted expert bot, "acceptance" configuration, through b2_support.run_inprocess.
        with S.expert_modules(api) as expert:
            cfg = S.config_by_name(expert, "acceptance")
            start, wall = time.process_time(), time.time()
            final, stats = state, dict(cpu=0.0)
            try:
                final, _, stats = S.run_inprocess(expert, state, cfg)
                row.update(outcome=final.outcome, haul=int(engine.haul(final)), error=None)
            except Exception as exc:  # recorded as Haul 0, never retried
                row.update(outcome="crash", haul=0, error=f"{type(exc).__name__}: {exc}",
                           trace=traceback.format_exc()[-1500:])
            row.update(ticks=int(final.tick), calls=int(final.calls), max_depth=int(final.max_depth),
                       shield=int(final.rig.tiers[3]), policy_cpu=round(stats["cpu"], 2),
                       process_cpu=round(time.process_time() - start, 2), wall=round(time.time() - wall, 1),
                       refusals={})
            return row
    sys.path[:0] = [str(api), str(ROOT / "deephaul/baselines"), str(ROOT / "deephaul/planners/a")]
    import frp
    info = S.episode_info(state.config, oracle=oracle_projection(state) if agent == "frp_truth" else None)
    return _loop(row, state, frp.make_policy(), info, engine, enrich_observation, public_reply, refusals)


def provenance():
    """The commit and FRP sources a row was played with."""
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "deephaul", "tests/B3", "tests/B2"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return dict(commit=head, dirty=bool(dirty), frp_dir=str(ROOT / "deephaul/baselines"))


def _loop(row, state, policy, info, engine, enrich_observation, public_reply, refusals):
    cpu = 0.0
    empty_belief = 0
    start = time.process_time()
    wall = time.time()
    try:
        t = time.process_time()
        policy.reset(info)
        cpu += time.process_time() - t
        obs = enrich_observation(engine.observe(state), None)
        while state.outcome == "running":
            t = time.process_time()
            action = policy.act(obs)
            cpu += time.process_time() - t
            belief = getattr(policy, "belief", None)
            empty_belief += belief is not None and not len(belief.particles)
            state, full = engine.step(state, action)
            reason = full.get("error") or full.get("interrupted")
            if reason:
                if reason == "heat_lock" and action.get("type") == "moves":
                    seq = action["seq"][full.get("executed", 0):]
                    if seq:
                        dx, dy = OFFSETS[seq[0]]
                        x, y = state.rig.x + dx, state.rig.y + dy
                        if 0 <= x < state.know.ore_k.shape[1] and 0 <= y < state.know.ore_k.shape[0] \
                                and state.know.ore_k[y, x]:
                            reason = "heat_lock_ore"
                refusals[reason] = refusals.get(reason, 0) + 1
            obs = enrich_observation(engine.observe(state), public_reply(full))
        row.update(outcome=state.outcome, haul=int(engine.haul(state)), error=None)
    except Exception as exc:  # recorded as Haul 0, never retried
        row.update(outcome="crash", haul=0, error=f"{type(exc).__name__}: {exc}",
                   trace=traceback.format_exc()[-1500:])
    row.update(ticks=int(state.tick), calls=int(state.calls), max_depth=int(state.max_depth),
               shield=int(state.rig.tiers[3]), policy_cpu=round(cpu, 2),
               process_cpu=round(time.process_time() - start, 2), wall=round(time.time() - wall, 1),
               refusals=refusals)
    belief = getattr(policy, "belief", None)
    if belief is not None:
        row.update(guards=policy.guards, rebuilds=belief.rebuilds, proposals=belief.proposals,
                   accepted=belief.accepted, empty_belief_calls=empty_belief)
    return row


def table(paths, expected=None):
    """Summary over the expected seeds. Every (agent, seed) must have exactly one row; a missing row
    (for example a game killed by the per-game time limit) counts as Haul 0 and is listed."""
    import statistics as st
    rows = [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]
    by, duplicates = {}, []
    for r in rows:
        if r["seed"] in by.setdefault(r["agent"], {}):
            duplicates.append((r["agent"], r["seed"]))
        by[r["agent"]][r["seed"]] = r
    if duplicates:
        raise SystemExit(f"duplicate rows: {duplicates}")
    seeds = list(expected) if expected is not None else sorted(set().union(*(set(v) for v in by.values())))
    missing = [(a, s) for a in by for s in seeds if s not in by[a]]
    for a, s in missing:
        by[a][s] = dict(agent=a, seed=s, outcome="missing", haul=0, policy_cpu=float("nan"), refusals={},
                        vent=next((by[b][s]["vent"] for b in by if s in by[b] and "vent" in by[b][s]), None))
    commits = sorted({(r.get("commit"), r.get("dirty")) for a in by for r in by[a].values() if r.get("commit")})
    print(f"seeds {len(seeds)}: {seeds[0]}..{seeds[-1]}; rows {len(rows)}; missing {missing}; commits {commits}")
    print(f"rules_version {sorted({r.get('rules_version') for a in by for r in by[a].values() if r.get('rules_version')})}, "
          f"variant {sorted({r.get('variant') for a in by for r in by[a].values() if r.get('variant')})}")
    print("| agent | games | arrivals | mean Haul | median Haul | crashes | mean policy CPU s/game | max | mean process CPU s/game |")
    print("|---|---|---|---|---|---|---|---|---|")
    for agent in AGENTS:
        if agent not in by:
            continue
        rs = [by[agent][s] for s in seeds]
        hauls = [r["haul"] for r in rs]
        cpus = [r["policy_cpu"] for r in rs if r["outcome"] != "missing"]
        pcpu = [r["process_cpu"] for r in rs if r["outcome"] != "missing"]
        print(f"| {agent} | {len(rs)} | {sum(r['outcome'] == 'arrived' for r in rs)} | {st.mean(hauls):.1f} | "
              f"{st.median(hauls):.1f} | {sum(r['outcome'] == 'crash' for r in rs)} | {st.mean(cpus):.1f} | "
              f"{max(cpus):.1f} | {st.mean(pcpu):.1f} |")
    for agent in AGENTS:
        if agent in by:
            outcomes = {}
            for s in seeds:
                outcomes[by[agent][s]["outcome"]] = outcomes.get(by[agent][s]["outcome"], 0) + 1
            print(f"outcomes {agent}: {json.dumps(outcomes, sort_keys=True)}")
    ref = next(iter(by))
    for vent in (False, True):
        sub = [s for s in seeds if by[ref][s].get("vent") == vent]
        line = ", ".join(f"{a} {sum(by[a][s]['haul'] for s in sub) / max(1, len(sub)):.1f} "
                         f"({sum(by[a][s]['outcome'] == 'arrived' for s in sub)} arrived)" for a in AGENTS if a in by)
        print(f"{'vent' if vent else 'dense'} maps ({len(sub)}): mean Haul {line}")
    for a, b in (("frp", "expert"), ("frp_truth", "expert"), ("frp", "frp_truth")):
        if a in by and b in by:
            d = [by[a][s]["haul"] - by[b][s]["haul"] for s in seeds]
            print(f"paired {a} vs {b}: wins {sum(x > 0 for x in d)}, ties {sum(x == 0 for x in d)}, "
                  f"losses {sum(x < 0 for x in d)}, mean difference {sum(d) / len(d):.1f}")
    for a in ("frp", "frp_truth"):
        if a in by and "expert" in by:
            ta, te = sum(by[a][s]["haul"] for s in seeds), sum(by["expert"][s]["haul"] for s in seeds)
            print(f"{a} / expert total Haul: {ta} / {te} = {ta / te:.3f}" if te else f"{a}: expert total 0")
    for a in ("frp", "frp_truth"):
        if a in by:
            rs = [by[a][s] for s in seeds if by[a][s]["outcome"] != "missing"]
            print(f"belief {a}: guard hits {sum(r.get('guards', 0) for r in rs)} in {sum(r.get('calls', 0) for r in rs)} calls, "
                  f"calls with an empty belief {sum(r.get('empty_belief_calls', 0) for r in rs)}, "
                  f"proposals {sum(r.get('proposals', 0) for r in rs)}, accepted {sum(r.get('accepted', 0) for r in rs)}")
    refusals = {}
    for a in by:
        tot = {}
        for s in seeds:
            for k, v in by[a][s].get("refusals", {}).items():
                tot[k] = tot.get(k, 0) + v
        refusals[a] = tot
    print("refusals by reason (expert not instrumented):", json.dumps(refusals, sort_keys=True))


def paired(old_path, new_path, agent):
    """Paired comparison of two runs of one agent on the measurement seeds (new minus old)."""
    def load(path):
        rows = {}
        for line in Path(path).read_text().splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r["agent"] == agent:
                if r["seed"] in rows:
                    raise SystemExit(f"duplicate {agent} row for seed {r['seed']} in {path}")
                rows[r["seed"]] = r
        return rows
    old, new = load(old_path), load(new_path)
    missing = [s for s in MEASURE if s not in old or s not in new]
    if missing:
        raise SystemExit(f"missing {agent} rows: {missing}")
    print(f"{agent}: old {sorted({r['commit'] for r in old.values()})}, new {sorted({r['commit'] for r in new.values()})}")
    for label, seeds in (("all", list(MEASURE)), ("dense", [s for s in MEASURE if not old[s]["vent"]]),
                         ("vent", [s for s in MEASURE if old[s]["vent"]])):
        d = [new[s]["haul"] - old[s]["haul"] for s in seeds]
        print(f"{label} ({len(seeds)}): new vs old wins {sum(x > 0 for x in d)}, ties {sum(x == 0 for x in d)}, "
              f"losses {sum(x < 0 for x in d)}, mean difference {sum(d) / len(d):.1f}; arrivals old "
              f"{sum(old[s]['outcome'] == 'arrived' for s in seeds)} new {sum(new[s]['outcome'] == 'arrived' for s in seeds)}; "
              f"mean Haul old {sum(old[s]['haul'] for s in seeds) / len(seeds):.1f} new "
              f"{sum(new[s]['haul'] for s in seeds) / len(seeds):.1f}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        agent, seed, out = sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
        if agent not in AGENTS:
            raise SystemExit(f"unknown agent {agent}")
        devnull = open(os.devnull, "w")
        real_stderr, sys.stderr = sys.stderr, devnull  # the FRP prints one DH_METRICS line per call
        try:
            result = play(agent, seed)
        finally:
            sys.stderr = real_stderr
        with out.open("a") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps({k: result[k] for k in ("agent", "seed", "vent", "outcome", "haul", "policy_cpu", "refusals")}))
    elif sys.argv[1] == "paired":
        paired(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "table":
        args = sys.argv[2:]
        measure = "--measure" in args
        table([a for a in args if a != "--measure"], MEASURE if measure else None)
