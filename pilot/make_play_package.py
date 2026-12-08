"""Build the upload package for the playable browser game (nothing secret, no personal details, no git history).

usage: make_play_package.py STAGING_DIR OUT.zip
  1. Replays 64 R1 games (Codex c_cap, Opus o_cap, Fable f_cap, the scripted bot; rules dh-0.3, fog) through the engine
     from their logged actions, checking tick, position, fuel, hull, credits, cargo, tiers and outcome after every call
     and the final Haul against the summary row. Any mismatch aborts the build.
  2. Copies an allow-list of engine source (deephaul/core/*.py, deephaul/schemas/{__init__,validate}.py and only the
     schema files the engine loaded during those replays) into STAGING_DIR/engine, adds play_adapter.py, the dh-0.3
     rules text, per-seed replay files, native reference values for the Pyodide parity gate, and a SHA-256 manifest.
  3. Writes OUT.zip with zipfile (fixed timestamps, no owner or path metadata) and scans every extracted byte for
     personal data and key material; any hit aborts and deletes the zip.
SPEC.md is written separately and must already be in STAGING_DIR."""
import hashlib, json, re, shutil, sys, zipfile
from pathlib import Path

sys.dont_write_bytecode = True   # importing play_adapter from the staging folder must not leave __pycache__ behind

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from deephaul.core import engine  # noqa: E402
import deephaul.schemas.validate as V  # noqa: E402
import arm_table as A  # noqa: E402

import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
D = RUNS_DIR
PLAYERS = [("codex", "R1v03", "codex", "gpt-6.2-astra", "GPT-6.2 Astra (Codex CLI), effort high"),
           ("opus", "R1v03", "claude", "claude-opus-5-5", "Claude Opus 5.5 (Claude Code CLI), effort high"),
           ("fable", "R1v03", "claude", "claude-fable-5-2", "Claude Fable 5.2 (Claude Code CLI), effort high")]
ADAPTER = '''"""The only interface the browser UI may call (DeepHaul rules dh-0.3, fog). Do not call deephaul.core directly.

new_game(seed) -> (state, obs)        obs: what an LLM player was shown (fogged map, status, last receipt)
act(state, action) -> (state, receipt, obs)
    action: a dict exactly as in the rules' action schema, e.g. {"type": "moves", "seq": "DDR"}; None = an invalid reply
    receipt: the public receipt an LLM player saw after the action
reveal(state) -> dict                  the true map, for the end-of-game screen only (never during play)
haul(state) -> int                     the score
"""
from deephaul.core import engine
from deephaul.core.wire import enrich_observation, public_reply

RULES_VERSION = "dh-0.3"


def new_game(seed):
    state = engine.reset(int(seed), engine.make_config(variant="fog", rules_version=RULES_VERSION))
    return state, enrich_observation(engine.observe(state), None)


def act(state, action):
    state, full = engine.step(state, action)
    pub = public_reply(full)
    return state, pub, enrich_observation(engine.observe(state), pub)


def reveal(state):
    return {"terrain": state.terrain.tolist(), "ore": state.ore.tolist(), "hazard": (state.hazard != 0).astype(int).tolist()}


def haul(state):
    return int(engine.haul(state))
'''
PARITY = '''"""Parity gate for the DeepHaul play package. The engine running here (native CPython or Pyodide) must reproduce
the 16 reference maps and all 64 recorded games exactly. If anything fails, stop and report: never edit engine/.

native:  python tests/parity_check.py PACKAGE_DIR
Pyodide: copy the package into the Pyodide filesystem, then run main("/path/to/package") (returns the list of failures)."""
import hashlib, json, sys
from pathlib import Path


def main(pkg):
    pkg = Path(pkg)
    sys.path.insert(0, str(pkg / "engine"))
    import play_adapter as P
    ref = json.loads((pkg / "reference" / "native_reference.json").read_text())
    fails = []
    for r in ref["seeds"]:
        st, obs = P.new_game(int(r["seed"]))
        if hashlib.sha256(json.dumps(P.reveal(st), separators=(",", ":")).encode()).hexdigest() != r["map_sha256"]:
            fails.append(("map", r["seed"]))
        if hashlib.sha256(json.dumps(obs, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != r["first_obs_sha256"]:
            fails.append(("first observation", r["seed"]))
    games = steps = 0
    for f in sorted((pkg / "replays").glob("map*.json")):
        d = json.loads(f.read_text())
        for key, g in d["games"].items():
            st, _ = P.new_game(int(d["seed"]))
            for fr in g["frames"]:
                st, receipt, obs = P.act(st, fr["action"])
                steps += 1
                rig = st.rig
                got = dict(tick=st.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull, credits=rig.credits,
                           cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=st.outcome)
                if any(got[k] != fr[k] for k in got):
                    fails.append(("frame", d["seed"], key, fr["i"]))
                    break
            if P.haul(st) != g["haul"]:
                fails.append(("haul", d["seed"], key, P.haul(st), g["haul"]))
            games += 1
    print(f"parity: {len(ref['seeds'])} maps, {games} games, {steps} steps; failures {len(fails)}: {fails[:10]}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
'''
PATTERNS = [rb"/home/", rb"C:\\\\Users", rb"C:/Users", rb"/tmp/claude", rb"sk-ant",
            rb"sk-proj", rb"sk-or-", rb"DH_[A-Z]+_API", rb"API_KEY", rb"Bearer ", rb"\.secrets", rb"api\.env",
            rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}"]
# Extra patterns (regular expressions, comma-separated), for example a name, without writing them into the repository.
PATTERNS += [p.strip().encode() for p in os.environ.get("DH_LEAK_PATTERNS", "").split(",") if p.strip()]


def check(row, st, log):
    rig = st.rig
    got = dict(tick=st.tick, pos=[rig.x, rig.y], fuel=rig.fuel, hull=rig.hull, credits=rig.credits,
               cargo=list(rig.cargo), tiers=list(rig.tiers), outcome=st.outcome)
    bad = [k for k in got if k in row and row[k] != got[k]]
    if bad:
        log.append((row["i"], {k: (row[k], got[k]) for k in bad}))
    return got


def replay(sub, tag, seed, summary_haul):
    rows = [json.loads(l) for l in open(D / sub / f"{tag}.calls.jsonl") if l.strip()]
    st = engine.reset(seed, engine.make_config(variant="fog", rules_version="dh-0.3"))
    frames, bad = [], []
    for r in rows:
        st, full = engine.step(st, r["action"])
        got = check(r, st, bad)
        frames.append(dict(i=r["i"], action=r["action"], valid=bool(r.get("valid")), error=r.get("error"),
                           notes=(r.get("notes") or "")[:2000], **got))
    h = int(engine.haul(st))
    if bad or h != summary_haul:
        raise SystemExit(f"replay mismatch {tag}: {bad[:3]} haul {h} vs summary {summary_haul}")
    return dict(frames=frames, haul=h, outcome=st.outcome, ticks=st.tick, calls=len(rows))


def main():
    stage, out = Path(sys.argv[1]), Path(sys.argv[2])
    if not (stage / "SPEC.md").exists():
        raise SystemExit("write STAGING_DIR/SPEC.md first")
    for sub in ("engine", "rules", "replays", "reference", "tests"):
        shutil.rmtree(stage / sub, ignore_errors=True)
    loaded = set()
    orig = V._load.__wrapped__ if hasattr(V._load, "__wrapped__") else V._load
    def rec(name):
        n = V._IDS.get(name, name)   # the same name resolution as validate._load
        if n.startswith("deephaul.") and n.endswith("/0.2"):
            n = n[len("deephaul."):-len("/0.2")]
        loaded.add(n if n.endswith(".schema.json") else n + ".schema.json")
        return orig(name)
    if hasattr(orig, "cache_clear"):
        orig.cache_clear()
    V._load = rec
    games = {s: {} for s in A.V.SEEDS}
    for key, sub, backend, model, label in PLAYERS:
        rows = A.rows(D, sub, backend, model, "high")
        assert sorted(rows) == sorted(A.V.SEEDS), (key, len(rows))
        for s, r in rows.items():
            games[s][key] = dict(player=label, **replay(sub, r["tag"], s, r["haul"]))
    bot = {}
    for l in open(D / "R1exp_v03" / "summary.jsonl"):
        r = json.loads(l)
        if r["backend"] == "expert" and r.get("variant") == "fog" and r["seed"] in A.V.SEEDS:
            bot[r["seed"]] = r
    assert sorted(bot) == sorted(A.V.SEEDS)
    for s, r in bot.items():
        games[s]["bot"] = dict(player="Scripted bot written by the game's designer", **replay("R1exp_v03", r["tag"], s, r["haul"]))
    V._load = orig
    # engine allow-list
    eng = stage / "engine"
    (eng / "deephaul" / "core").mkdir(parents=True); (eng / "deephaul" / "schemas").mkdir(parents=True)
    (eng / "deephaul" / "__init__.py").write_bytes((ROOT / "deephaul" / "__init__.py").read_bytes())
    for p in sorted((ROOT / "deephaul" / "core").glob("*.py")):
        shutil.copyfile(p, eng / "deephaul" / "core" / p.name)
    for n in ["__init__.py", "validate.py"] + sorted(loaded):
        shutil.copyfile(ROOT / "deephaul" / "schemas" / n, eng / "deephaul" / "schemas" / n)
    (eng / "play_adapter.py").write_text(ADAPTER)
    (stage / "rules").mkdir(); shutil.copyfile(HERE / "RULES_dh03.md", stage / "rules" / "RULES_dh03.md")
    shutil.rmtree(stage / "tests", ignore_errors=True); (stage / "tests").mkdir()
    (stage / "tests" / "parity_check.py").write_text(PARITY)
    # replays and index
    (stage / "replays").mkdir()
    index = []
    for i, s in enumerate(A.V.SEEDS):
        (stage / "replays" / f"map{i + 1:02d}_{s}.json").write_text(json.dumps(dict(seed=str(s), map=i + 1, games=games[s]), separators=(",", ":")))
        index.append(dict(map=i + 1, seed=str(s), file=f"map{i + 1:02d}_{s}.json",
                          results={k: dict(player=g["player"], outcome=g["outcome"], haul=g["haul"]) for k, g in games[s].items()}))
    (stage / "replays" / "index.json").write_text(json.dumps(index, indent=1))
    # native reference for the parity gate: map hashes per seed, from the shipped adapter
    sys.path.insert(0, str(eng))
    import play_adapter as P
    ref = []
    for s in A.V.SEEDS:
        st, obs = P.new_game(s)
        tv = P.reveal(st)
        ref.append(dict(seed=str(s), map_sha256=hashlib.sha256(json.dumps(tv, separators=(",", ":")).encode()).hexdigest(),
                        first_obs_sha256=hashlib.sha256(json.dumps(obs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()))
    (stage / "reference").mkdir()
    (stage / "reference" / "native_reference.json").write_text(json.dumps(dict(
        how="map_sha256 = sha256 of json.dumps(play_adapter.reveal(new_game(seed)[0]), separators=(',', ':')); "
            "first_obs_sha256 = sha256 of json.dumps(new_game(seed)[1], sort_keys=True, separators=(',', ':'))",
        python=sys.version.split()[0], numpy=np.__version__, seeds=ref), indent=1))
    # manifest of engine files (must come back byte-identical)
    man = {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(eng.rglob("*"))
           if p.is_file() and "__pycache__" not in p.parts}   # the manifest lists exactly the files the zip ships
    (stage / "reference" / "engine_manifest_sha256.json").write_text(json.dumps(man, indent=1))
    # zip: fixed timestamps, no extra metadata
    if out.exists():
        out.unlink()
    files = sorted(p for p in stage.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            zi = zipfile.ZipInfo(str(Path("deephaul_play_package") / p.relative_to(stage)), date_time=(2026, 11, 26, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes())
    hits = []
    with zipfile.ZipFile(out) as z:
        for n in z.namelist():
            b = z.read(n)
            for pat in PATTERNS:
                for m in re.finditer(pat, n.encode() + b"\n" + b, re.I):
                    hits.append((n, pat.decode(), b[max(0, m.start() - 40): m.end() + 40]))
    if hits:
        out.unlink()
        for h in hits[:20]:
            print("SCAN HIT", h)
        raise SystemExit(f"{len(hits)} scan hits; zip deleted")
    print(f"{out}: {len(files)} files, {out.stat().st_size // 1024} KB; schemas loaded {sorted(loaded)}; 64 games replayed with 0 mismatches; scan clean")


if __name__ == "__main__":
    main()
