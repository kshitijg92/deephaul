"""Build the upload package for the site's Highlights tab and per-highlight clips.

usage: make_highlight_package.py HIGHLIGHTS.json REEL.md BRIEF.md OUT_DIR OUT.zip
  For every game cited by the reel that is not already in the play package (the 64 games of c_cap, o_cap, f_cap and the
  bot on Maps 1-16), re-plays the logged actions through the engine (rules dh-0.3, fog) and checks tick, position,
  fuel, hull, credits, cargo, tiers and outcome after every call, and the final Haul against the game's summary row.
  Any mismatch aborts. Frames carry the visible notes and, for the journal arm, the visible journal entry.
  Writes highlight_replays/<folder>__<tag>.json, an index, the reel and the brief, then zips and scans as
  make_play_package does."""
import json, re, shutil, sys, zipfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from deephaul.core import engine  # noqa: E402
import make_play_package as MP  # noqa: E402  (PATTERNS, check)

import os  # noqa: E402
RUNS_DIR = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")  # game logs
D = RUNS_DIR
IN_SITE = {("R1v03", "codex", "gpt-6.2-astra", None), ("R1v03", "claude", "claude-opus-5-5", None),
           ("R1v03", "claude", "claude-fable-5-2", None), ("R1exp_v03", "expert", None, None)}
REDACT = re.compile(r"\breq_[A-Za-z0-9]{8,}")


def summary_row(folder, tag):
    rows = [json.loads(l) for l in open(D / folder / "summary.jsonl") if l.strip()]
    rows = [r for r in rows if r["tag"] == tag and not str(r["outcome"]).startswith("quota_stop")]
    if not rows:
        raise SystemExit(f"no summary row for {folder}/{tag}")
    return rows[-1]   # the last attempt with this tag is the one whose call log is on disk


def replay(folder, row):
    calls = [json.loads(l) for l in open(D / folder / f"{row['tag']}.calls.jsonl") if l.strip()]
    st = engine.reset(int(row["seed"]), engine.make_config(variant="fog", rules_version="dh-0.3"))
    frames, bad = [], []
    for r in calls:
        st, full = engine.step(st, r["action"])
        got = MP.check(r, st, bad)
        fr = dict(i=r["i"], action=r["action"], valid=bool(r.get("valid")), error=r.get("error"),
                  notes=REDACT.sub("req_[redacted]", (r.get("notes") or "")[:2000]), **got)
        if r.get("journal"):
            fr["journal"] = REDACT.sub("req_[redacted]", r["journal"][:2000])
        frames.append(fr)
    h = int(engine.haul(st))
    if bad or h != row["haul"]:
        raise SystemExit(f"replay mismatch {folder}/{row['tag']}: {bad[:3]} haul {h} vs summary {row['haul']}")
    return dict(frames=frames, haul=h, outcome=st.outcome, ticks=st.tick, calls=len(calls))


def main():
    hl, reel, brief, out, zpath = (Path(a) for a in sys.argv[1:6])
    H = json.loads(hl.read_text())
    shutil.rmtree(out, ignore_errors=True)
    (out / "highlight_replays").mkdir(parents=True)
    index, done = [], set()
    for h in H["highlights"]:
        for p in h["players"]:
            folder, tag = p["folder"], p["tag"]
            row = summary_row(folder, tag)
            key = (folder, row["backend"], row["model"] if row["backend"] != "expert" else None, row.get("hint") or None)
            in_site = key in IN_SITE and row.get("think") in ("high", None) and int(row["seed"]) in MP.A.V.SEEDS
            if (folder, tag) in done:
                continue
            done.add((folder, tag))
            if in_site:
                index.append(dict(highlight=h["id"], folder=folder, tag=tag, in_play_package=True, seed=str(row["seed"])))
                continue
            g = replay(folder, row)
            name = f"{folder}__{tag}.json"
            (out / "highlight_replays" / name).write_text(json.dumps(dict(
                seed=str(row["seed"]), folder=folder, tag=tag, model=row["model"], effort=row.get("think"),
                hint=row.get("hint"), rules_version=row.get("rules_version"), player=p.get("name") or row["model"],
                arm=p.get("arm"), **g), separators=(",", ":")))
            index.append(dict(highlight=h["id"], folder=folder, tag=tag, in_play_package=False, file=name,
                              seed=str(row["seed"]), frames=len(g["frames"]), haul=g["haul"], outcome=g["outcome"]))
    (out / "highlight_replays" / "index.json").write_text(json.dumps(index, indent=1))
    shutil.copyfile(hl, out / "highlights.json"); shutil.copyfile(reel, out / "HIGHLIGHTS_REEL.md")
    shutil.copyfile(brief, out / "HIGHLIGHTS_TAB_BRIEF.md")
    if zpath.exists():
        zpath.unlink()
    files = sorted(p for p in out.rglob("*") if p.is_file())
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            zi = zipfile.ZipInfo(str(Path("deephaul_highlights_package") / p.relative_to(out)), date_time=(2026, 11, 26, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes())
    hits = []
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            b = z.read(n)
            for pat in MP.PATTERNS + [rb"req_[A-Za-z0-9]{8,}"]:
                for m in re.finditer(pat, n.encode() + b"\n" + b, re.I):
                    hits.append((n, pat.decode(), b[max(0, m.start() - 40): m.end() + 40]))
    if hits:
        zpath.unlink()
        for x in hits[:20]:
            print("SCAN HIT", x)
        raise SystemExit(f"{len(hits)} scan hits; zip deleted")
    new = [x for x in index if not x["in_play_package"]]
    print(f"{zpath}: {len(files)} files, {zpath.stat().st_size // 1024} KB; {len(new)} new games replayed with 0 mismatches "
          f"({sum(x['frames'] for x in new)} turns); {len(index) - len(new)} already in the play package; scan clean")


if __name__ == "__main__":
    main()
