"""Golden action traces of the expert, one per configuration family, on fixture worlds.

Worlds: dev:000 (fog, complete episode) for every family, and four C0 tiny worlds
(full, complete episode) for every family. Tiny profiles need a single-profile dh_api
build (E-012), made once per profile under the caller's api_root.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys

import b2_support as S

TINY = ("tiny-hot-kit", "tiny-elective-recall", "tiny-owned-bits", "tiny-tight-fuel")


def trace_specs():
    specs = [dict(name=f"dev000-fog-{f}", world="dev:000", variant="fog", family=f) for f in S.FAMILIES]
    specs += [dict(name=f"{w}-full-{f}", world=w, variant="full", family=f) for w in TINY for f in S.FAMILIES]
    return specs


def api_for(api_root: Path, profile: str) -> Path:
    target = api_root / f"api-{profile}"
    if not (target / "dh_api").exists():
        args = [sys.executable, "-B", "-m", "deephaul", "build-dh-api", "--output", str(target)]
        if profile != "default":
            args += ["--profile", profile]
        subprocess.run(args, cwd=S.ROOT, check=True)
    return target


def start_state(spec):
    from deephaul.core import engine
    from deephaul.testing import fixtures
    if spec["world"].startswith("dev:"):
        return S.dev_state(int(spec["world"][4:]), spec["variant"])
    config = engine.make_config(variant=spec["variant"], profile=spec["world"])
    return engine.initial_state(fixtures.tiny_world(spec["world"]), config)


def run_trace(api_root: Path, spec):
    from deephaul.core import engine
    profile = "default" if spec["world"].startswith("dev:") else spec["world"]
    with S.expert_modules(api_for(Path(api_root), profile)) as expert:
        final, actions, stats = S.run_inprocess(expert, start_state(spec), S.config_by_name(expert, spec["family"]))
    return dict(actions=actions, outcome=final.outcome, haul=engine.haul(final), tick=final.tick,
                calls=final.calls, bad=stats["bad"], repeats=stats["repeats"])


def _worker(args):
    return run_trace(*args)


def run_all(api_root: Path, specs, workers=S.MAX_WORKERS):
    for profile in sorted({"default" if s["world"].startswith("dev:") else s["world"] for s in specs}):
        api_for(api_root, profile)
    with ProcessPoolExecutor(max_workers=min(workers, S.MAX_WORKERS)) as pool:
        return dict(zip((s["name"] for s in specs), pool.map(_worker, [(str(api_root), s) for s in specs])))
