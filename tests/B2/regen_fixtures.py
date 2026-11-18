"""Regenerate B2's frozen fixtures: python tests/B2/regen_fixtures.py [pairs|traces|all].

Fixtures are frozen goldens: regenerate only after an intended, logged behaviour change.
"""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import b2_support as S  # noqa: E402


def golden_pairs(api):
    import b2_cases
    from deephaul.core import engine
    from deephaul.core.wire import enrich_observation
    from deephaul.schemas.validate import validate_action
    out = {}
    with S.expert_modules(api) as expert:
        for name, (builder, family) in sorted(b2_cases.cases().items()):
            state, prepare, expect = builder()
            policy = expert.ExpertPolicy(expert.ExpertConfig.from_dict(S.config_by_name(expert, family)))
            policy.reset(S.episode_info(state.config))
            prepare(policy)
            action = policy.act(enrich_observation(engine.observe(state), None))
            ok = validate_action(action, state.config) is None and expect(action)
            print(f"{'ok ' if ok else 'BAD'} {name:45s} {action}")
            out[name] = action
    return out


def traces(api_root):
    from b2_traces import run_all, trace_specs
    out = run_all(api_root, trace_specs())
    for name, trace in out.items():
        print(f"{name:40s} {trace['outcome']:10s} haul={trace['haul']:5d} actions={len(trace['actions'])} "
              f"bad={trace['bad']} repeats={trace['repeats']}")
    return out


def main(argv):
    what = argv[1] if len(argv) > 1 else "all"
    with tempfile.TemporaryDirectory() as tmp:
        api = S.build_api(Path(tmp) / "api")
        if what in ("pairs", "all"):
            S.save_fixture("golden_pairs.json", golden_pairs(api))
        if what in ("traces", "all"):
            S.save_fixture("golden_traces.json", traces(Path(tmp)))


if __name__ == "__main__":
    main(sys.argv)
