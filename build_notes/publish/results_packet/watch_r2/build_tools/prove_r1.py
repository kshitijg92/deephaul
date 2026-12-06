"""Step 1: prove the pipeline on the existing Round 1 site files before building anything new.

Rebuilds, from the game logs in runs_build/pilot:
  A. all 16 catalog files site/replays/mapNN_<seed>.dhz (64 games: Astra, Opus, Fable, scripted bot) and index.json,
     in legacy mode (frames carry notes[:2000], as the deployed files do) -> must be byte-identical;
  B. the deployed highlight replays site/highlight_replays/*.json that are not journal-arm games -> byte-identical
     (the three journal-arm files would need the `journal` prose decoded; they are listed as skipped);
  C. the same 16 catalog files in public mode (the Round 2 mode: no notes) -> must equal the deployed file with the
     `notes` key deleted from every frame and nothing else changed.
Writes watch_r2/checks/r1_proof.json.  The rebuilt Round 1 files are compared in memory and not kept: they carry the
models' notes, which nothing under watch_r2/ should hold.

usage: python -B tools/prove_r1.py
"""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dhlib as L  # noqa: E402

WORK = HERE.parent
# pilot/v1_table.py:21-24 (SEEDS), copied; checked below against the deployed index
SEEDS = [355464386698371550, 6586889754634354150, 6512461735687360041, 7225987709779652640, 5255933266679340292,
         7232494565963692625, 4778693756383159972, 4907329340975224702, 1446832003221204222, 544141320441137557,
         5327315710784119553, 5365399989099378302, 3341847396061438903, 9052160405723337084, 5584400935043824303,
         4888384186593170927]
# pilot/make_play_package.py:30-32 (PLAYERS) and :171 (bot)
PLAYERS = [("codex", "R1v03", "codex", "gpt-6.2-astra", "GPT-6.2 Astra (Codex CLI), effort high"),
           ("opus", "R1v03", "claude", "claude-opus-5-5", "Claude Opus 5.5 (Claude Code CLI), effort high"),
           ("fable", "R1v03", "claude", "claude-fable-5-2", "Claude Fable 5.2 (Claude Code CLI), effort high")]
BOT_LABEL = "Scripted bot written by the game's designer"
REDACT = re.compile(r"\breq_[A-Za-z0-9]{8,}")          # make_highlight_package.py:23


def arm_rows(sub, backend, model, think):
    """pilot/arm_table.py rows(): the last summary row per seed for (backend, model, think), fog, no hint, dh-0.3,
    quota stops left out."""
    last = {}
    for _, r in L.summary_rows(sub):
        if (r["backend"], r["model"], r.get("think")) == (backend, model, think) and r.get("variant") == "fog" \
                and (r.get("hint") or None) is None and r.get("rules_version") == "dh-0.3" and r["seed"] in SEEDS \
                and not str(r["outcome"]).startswith("quota_stop"):
            last[r["seed"]] = r
    return last


def sha(b):
    return hashlib.sha256(b).hexdigest()


def first_diff(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return dict(offset=n, rebuilt=a[max(0, n - 40):n + 40].decode("ascii", "replace"),
                deployed=b[max(0, n - 40):n + 40].decode("ascii", "replace"))


def catalog(legacy):
    games = {s: {} for s in SEEDS}
    for key, sub, backend, model, label in PLAYERS:
        rows = arm_rows(sub, backend, model, "high")
        assert sorted(rows) == sorted(SEEDS), (key, len(rows))
        for s, r in rows.items():
            games[s][key] = dict(player=label, **L.replay(sub, r["tag"], s, r, legacy=legacy))
    bot = {}
    for _, r in L.summary_rows("R1exp_v03"):
        if r["backend"] == "expert" and r.get("variant") == "fog" and r["seed"] in SEEDS:
            bot[r["seed"]] = r
    assert sorted(bot) == sorted(SEEDS)
    for s, r in bot.items():
        games[s]["bot"] = dict(player=BOT_LABEL, **L.replay("R1exp_v03", r["tag"], s, r, legacy=legacy))
    return games


def main():
    (WORK / "checks").mkdir(exist_ok=True)
    report = dict(catalog=[], index=None, highlights=[], public_mode=[])

    # ---- A. the 16 catalog files, legacy mode ------------------------------------------------------------------
    games = catalog("notes")
    index = []
    refused_cat = refused_hl = 0
    for i, s in enumerate(SEEDS):
        name = f"map{i + 1:02d}_{s}"
        js = L.map_file(s, i + 1, games[s])
        gz = L.dhz(js)
        dep = (L.SITE / "replays" / f"{name}.dhz").read_bytes()
        dep_js = gzip.decompress(dep)
        refused_cat += sum(fr["valid"] and fr["error"] is not None for g in json.loads(dep_js)["games"].values() for fr in g["frames"])
        row = dict(file=f"{name}.dhz", games=len(games[s]), frames=sum(len(g["frames"]) for g in games[s].values()),
                   json_bytes=len(js), dhz_bytes=len(gz), rebuilt_sha256=sha(gz), deployed_sha256=sha(dep),
                   json_identical=js == dep_js, dhz_identical=gz == dep)
        if not row["json_identical"]:
            row["first_difference"] = first_diff(js, dep_js)
        report["catalog"].append(row)
        print(f"A {name}.dhz  json {'==' if row['json_identical'] else '!='}  dhz {'==' if row['dhz_identical'] else '!='}"
              f"  {len(gz)} bytes  sha256 {row['rebuilt_sha256'][:16]}", flush=True)
        index.append(dict(map=i + 1, seed=str(s), file=f"{name}.json",
                          results={k: dict(player=g["player"], outcome=g["outcome"], haul=g["haul"]) for k, g in games[s].items()}))
    ix = json.dumps(index, indent=1).encode()
    dep_ix = (L.SITE / "replays/index.json").read_bytes()
    report["index"] = dict(identical=ix == dep_ix, bytes=len(ix), rebuilt_sha256=sha(ix), deployed_sha256=sha(dep_ix))
    print("A index.json", "==" if ix == dep_ix else "!=", flush=True)

    # ---- B. deployed highlight replays (make_highlight_package.py), legacy mode ---------------------------------
    hl = json.loads((L.SITE / "highlights.json").read_text())
    runs = {p["file"]: p for h in hl["highlights"] for p in h["players"] if not p["in_play_package"]}
    for path in sorted((L.SITE / "highlight_replays").glob("*.json")):
        if path.name == "index.json":
            continue
        folder, tag = path.name[:-len(".json")].split("__", 1)
        refused_hl += sum(fr["valid"] and fr["error"] is not None for fr in json.loads(path.read_bytes())["frames"])
        if "_hint-journal" in tag:
            report["highlights"].append(dict(file=path.name, skipped="journal-arm game: rebuilding it needs the model's "
                                             "journal prose decoded, which this proof does not need"))
            print("B", path.name, "skipped (journal arm)", flush=True)
            continue
        _, row = L.summary_row(folder, tag)
        p = runs[path.name]
        g = L.replay(folder, tag, row["seed"], row, legacy="notes", redact=lambda t: REDACT.sub("req_[redacted]", t))
        js = L.compact(dict(seed=str(row["seed"]), folder=folder, tag=tag, model=row["model"], effort=row.get("think"),
                            hint=row.get("hint"), rules_version=row.get("rules_version"),
                            player=p.get("name") or row["model"], arm=p.get("arm"), **g))
        dep = path.read_bytes()
        r = dict(file=path.name, frames=len(g["frames"]), bytes=len(js), identical=js == dep,
                 rebuilt_sha256=sha(js), deployed_sha256=sha(dep))
        if js != dep:
            r["first_difference"] = first_diff(js, dep)
        report["highlights"].append(r)
        print("B", path.name, "==" if js == dep else "!=", flush=True)

    # ---- C. public mode on the same games: deployed minus the notes key, nothing else -------------------------
    pub = catalog(None)
    for i, s in enumerate(SEEDS):
        name = f"map{i + 1:02d}_{s}"
        js = L.map_file(s, i + 1, pub[s])
        dep = json.loads(gzip.decompress((L.SITE / "replays" / f"{name}.dhz").read_bytes()))
        dropped = 0
        for g in dep["games"].values():
            for fr in g["frames"]:
                del fr["notes"]
                dropped += 1
        expect = L.compact(dep)
        report["public_mode"].append(dict(file=f"{name}.dhz", notes_keys_removed_from_deployed=dropped,
                                          identical_to_deployed_minus_notes=js == expect,
                                          json_bytes=len(js), dhz_bytes=len(L.dhz(js)),
                                          contains_notes_key=b'"notes"' in js))
        print(f"C {name}  public == deployed-minus-notes: {js == expect}  ({dropped} notes keys)", flush=True)

    ok = (all(r["dhz_identical"] and r["json_identical"] for r in report["catalog"]) and report["index"]["identical"]
          and all(r.get("identical", True) for r in report["highlights"])
          and all(r["identical_to_deployed_minus_notes"] and not r["contains_notes_key"] for r in report["public_mode"]))
    report["all_ok"] = ok
    report["deployed_calls_valid_but_refused"] = dict(catalog=refused_cat, highlight_files=refused_hl)
    report["how"] = ("json = json.dumps(dict(seed=str(seed), map=n, games=...), separators=(',', ':')); "
                     ".dhz = gzip.compress(json, compresslevel=9, mtime=0)")
    (WORK / "checks/r1_proof.json").write_text(json.dumps(report, indent=1) + "\n")
    print("R1 PROOF", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
