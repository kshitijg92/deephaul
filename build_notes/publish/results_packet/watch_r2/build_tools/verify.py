"""Step 4: check every replay in the deliverable against its log, independently of the builders.

Engine: the copy the site ships (deephaul_deploy/site/engine/play_adapter.py: new_game, act, haul).  reveal() is never
called.  For every game in watch_r2/replays_r2/*.dhz and watch_r2/highlight_replays_r2/*.json:
  1. format: gzip header and deterministic re-compression (.dhz); exact key sets and key order at every level;
  2. frames == the log: one frame per log row, and i, action, valid, error, tick, pos, fuel, hull, credits, cargo,
     tiers, outcome equal the log row (the log is re-read here through the lexical projection);
  3. engine: the frames' actions are stepped through the engine from the seed; after every call the public status
     (tick, pos, fuel, hull, credits, cargo, tiers, outcome, calls_used) and the receipt (error, ok) must equal the frame;
  4. result: final outcome, haul, tick and position from the engine must equal
        the game's header, the last log row (tick, pos, outcome), the summary.jsonl row (outcome, haul, ticks, calls)
        and, for the 144 catalog games, the packet row (outcome, haul, ticks, calls);
  5. catalog: index.json agrees with the files; 16 maps x 9 players; labels are the packet's label strings.
Writes watch_r2/checks/verify.json.   usage: python -B tools/verify.py [--packet DIR]
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import projjson  # noqa: E402

WORK = HERE.parent
import os  # noqa: E402
if not os.environ.get("DH_SITE"):
    sys.exit("set DH_SITE to a folder laid out like the old game site (engine/ with play_adapter.py): "
             "a scripts/export_site.py output folder")
SITE = Path(os.environ["DH_SITE"])
PILOT = Path(os.environ.get("DH_RUNS") or next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "runs_build" / "pilot")
PACKET = HERE.parents[1]  # the results packet folder that holds watch_r2/
sys.path.insert(0, str(SITE / "engine"))
import play_adapter as A  # noqa: E402   (the shipped engine; byte-identical to the worktree's deephaul/core)

FRAME_KEYS = ["i", "action", "valid", "error", "tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome"]
GAME_KEYS = ["player", "frames", "haul", "outcome", "ticks", "calls"]
HL_KEYS = ["seed", "folder", "tag", "model", "effort", "hint", "rules_version", "player", "arm",
           "frames", "haul", "outcome", "ticks", "calls"]
LOG_FIELDS = {k: True for k in FRAME_KEYS}
GZIP_HEADER = bytes.fromhex("1f8b0800000000000203")


def log_rows(folder, tag):
    with open(PILOT / folder / f"{tag}.calls.jsonl", encoding="utf-8") as f:
        return [projjson.project(line, LOG_FIELDS) for line in f if line.strip()]


def summary_row(folder, tag):
    rows = []
    with open(PILOT / folder / "summary.jsonl", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                r = json.loads(line)
                if r["tag"] == tag and not str(r["outcome"]).startswith("quota_stop"):
                    rows.append((n, r))
    return rows[-1]


def check_game(ident, seed, game, folder, tag, packet_row=None):
    fails = []
    frames = game["frames"]
    # 2. frames == log
    rows = log_rows(folder, tag)
    if len(rows) != len(frames):
        fails.append(f"frames {len(frames)} != log rows {len(rows)}")
    for fr, r in zip(frames, rows):
        if list(fr) != FRAME_KEYS:
            fails.append(f"call {fr.get('i')}: frame keys {list(fr)}")
            break
        bad = [k for k in FRAME_KEYS if fr[k] != (bool(r[k]) if k == "valid" else r[k])]
        if bad:
            fails.append(f"call {fr['i']}: frame != log in {bad}")
            break
    # 3. engine replay through the shipped adapter
    state, obs = A.new_game(int(seed))
    steps = 0
    ok_differs = 0
    refused = {}
    for fr in frames:
        state, receipt, obs = A.act(state, fr["action"])
        steps += 1
        s = obs["status"]
        got = dict(i=s["calls_used"], tick=s["tick"], pos=s["pos"], fuel=s["fuel"], hull=s["hull"], credits=s["credits"],
                   cargo=[s["cargo"][k] for k in "hctaqn"],
                   tiers=[s["tiers"][k] for k in ("tank", "hull", "hold", "shield", "scanner")],
                   outcome=s["outcome"], error=receipt.get("error"))
        bad = [k for k, v in got.items() if fr[k] != v]
        if bad:
            fails.append(f"call {fr['i']}: engine != frame in {bad}")
            break
        ok_differs += receipt["ok"] != fr["valid"]
        if fr["valid"] and not receipt["ok"]:
            refused[receipt.get("error")] = refused.get(receipt.get("error"), 0) + 1
    s = obs["status"]
    final = dict(outcome=s["outcome"], haul=A.haul(state), ticks=s["tick"], pos=s["pos"], calls=s["calls_used"])
    # 4. result against header, last log row, summary row, packet row
    last = rows[-1]
    line, srow = summary_row(folder, tag)
    want = {
        "header": dict(outcome=game["outcome"], haul=game["haul"], ticks=game["ticks"], calls=game["calls"]),
        "last log row": dict(outcome=last["outcome"], ticks=last["tick"], pos=last["pos"], calls=last["i"]),
        "summary row": dict(outcome=srow["outcome"], haul=srow["haul"], ticks=srow["ticks"], calls=srow["calls"]),
    }
    if packet_row is not None:
        want["packet row"] = {k: packet_row[k] for k in ("outcome", "haul", "ticks", "calls")}
        if packet_row["summary_line"] != line:
            fails.append(f"packet summary_line {packet_row['summary_line']} != {line}")
    for name, w in want.items():
        bad = {k: (final[k], v) for k, v in w.items() if final[k] != v}
        if bad:
            fails.append(f"engine result != {name}: {bad}")
    return dict(id=ident, folder=folder, tag=tag, summary_line=line, seed=str(seed), frames=len(frames), steps=steps,
                outcome=final["outcome"], haul=final["haul"], ticks=final["ticks"], pos=final["pos"],
                logged=dict(outcome=srow["outcome"], haul=srow["haul"], ticks=srow["ticks"], pos=last["pos"]),
                compared_with=sorted(want), valid_ne_receipt_ok=ok_differs, valid_but_refused=refused, fails=fails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", type=Path, default=PACKET)
    args = ap.parse_args()
    fig = json.loads((args.packet / "figures.json").read_text())
    prow = {(g["map"], g["id"]): g for g in fig["outcomes"]["games"] if g["game"] == 1}
    order = [r["id"] for r in fig["outcomes"]["rows"] if r["group"] == "leaderboard"]
    report = dict(engine="deephaul_deploy/site/engine/play_adapter.py", rules_version=A.RULES_VERSION,
                  catalog=[], catalog_files=[], highlights=[], highlight_files=[], problems=[])

    # ---- catalog -------------------------------------------------------------------------------------------------
    cat = WORK / "replays_r2"
    index = json.loads((cat / "index.json").read_text())
    if [m["map"] for m in index] != list(range(1, 17)):
        report["problems"].append("index.json does not list maps 1..16 in order")
    on_disk = sorted(p.name for p in cat.glob("*.dhz"))
    if on_disk != sorted(m["file"].replace(".json", ".dhz") for m in index):
        report["problems"].append("index.json files != .dhz files on disk")
    for m in index:
        path = cat / m["file"].replace(".json", ".dhz")
        raw = path.read_bytes()
        js = gzip.decompress(raw)
        d = json.loads(js)
        probs = []
        if raw[:10] != GZIP_HEADER:
            probs.append("gzip header differs from the site's files")
        if gzip.compress(js, compresslevel=9, mtime=0) != raw:
            probs.append("not reproducible by gzip.compress(level 9, mtime 0)")
        if json.dumps(d, separators=(",", ":")).encode() != js:
            probs.append("JSON is not in the writer's compact form")
        if list(d) != ["seed", "map", "games"] or d["seed"] != m["seed"] or d["map"] != m["map"]:
            probs.append("top-level keys / seed / map")
        if list(d["games"]) != order or list(m["results"]) != order:
            probs.append("players are not the nine leaderboard ids in order")
        if list(m) != ["round", "game", "map", "seed", "file", "results"] or m["round"] != "Round 2" or m["game"] != 1:
            probs.append("index entry keys / round / game")
        for pid, g in d["games"].items():
            p = prow[(m["map"], pid)]
            if list(g) != GAME_KEYS:
                probs.append(f"{pid}: game keys {list(g)}")
            if g["player"] != p["label"] or p["seed"] != d["seed"]:
                probs.append(f"{pid}: label or seed differs from the packet row")
            if m["results"][pid] != dict(player=g["player"], outcome=g["outcome"], haul=g["haul"]):
                probs.append(f"{pid}: index result != file")
            r = check_game(f"map{m['map']:02d}/{pid}", d["seed"], g, p["folder"], p["tag"], p)
            r.update(map=m["map"], player=pid, label=g["player"])
            report["catalog"].append(r)
        report["catalog_files"].append(dict(file=path.name, map=m["map"], games=len(d["games"]),
                                            frames=sum(len(g["frames"]) for g in d["games"].values()),
                                            dhz_bytes=len(raw), json_bytes=len(js), problems=probs))
        report["problems"] += [f"{path.name}: {p}" for p in probs]
        print(f"{path.name}: {len(d['games'])} games, "
              f"{sum(len(r['fails']) for r in report['catalog'][-len(d['games']):])} game failures, {len(probs)} file problems", flush=True)

    # ---- highlight replays -----------------------------------------------------------------------------------------
    hl = WORK / "highlight_replays_r2"
    hindex = json.loads((hl / "index.json").read_text())
    named = {g["file"] for t, c in hindex.items() if t != "_about" for g in c["games"]}
    files = sorted(p.name for p in hl.glob("*.json") if p.name != "index.json")
    if sorted(named) != files:
        report["problems"].append("highlight index files != files on disk")
    for name in files:
        raw = (hl / name).read_bytes()
        d = json.loads(raw)
        probs = []
        if list(d) != HL_KEYS:
            probs.append(f"keys {list(d)}")
        if json.dumps(d, separators=(",", ":")).encode() != raw:
            probs.append("JSON is not in the writer's compact form")
        if name != f"{d['folder']}__{d['tag']}.json":
            probs.append("file name != folder__tag")
        r = check_game(name[:-5], d["seed"], d, d["folder"], d["tag"])
        r.update(label=d["player"], arm=d["arm"])
        report["highlights"].append(r)
        report["highlight_files"].append(dict(file=name, frames=len(d["frames"]), json_bytes=len(raw),
                                              dhz_bytes_if_gzipped=len(gzip.compress(raw, compresslevel=9, mtime=0)),
                                              problems=probs))
        report["problems"] += [f"{name}: {p}" for p in probs]
        print(f"{name}: {len(r['fails'])} failures, {len(probs)} file problems", flush=True)
    for title, c in hindex.items():
        if title == "_about":
            continue
        for g in c["games"]:
            r = next(x for x in report["highlights"] if x["id"] == g["file"][:-5])
            if (g["outcome"], g["haul"], g["ticks"], g["pos"], g["frames"]) != (r["outcome"], r["haul"], r["ticks"], r["pos"], r["frames"]):
                report["problems"].append(f"highlight index {title!r}: result differs from the replay")

    games = report["catalog"] + report["highlights"]
    report["totals"] = dict(
        catalog_games=len(report["catalog"]), highlight_games=len(report["highlights"]),
        frames=sum(g["frames"] for g in games), engine_steps=sum(g["steps"] for g in games),
        games_failed=sum(bool(g["fails"]) for g in games), file_problems=len(report["problems"]),
        calls_where_valid_ne_receipt_ok=sum(g["valid_ne_receipt_ok"] for g in games),
        catalog_calls_valid_but_refused=sum(g["valid_ne_receipt_ok"] for g in report["catalog"]),
        catalog_valid_but_refused_by_error={e: sum(g["valid_but_refused"].get(e, 0) for g in report["catalog"])
                                            for e in sorted({e for g in report["catalog"] for e in g["valid_but_refused"]})},
        catalog_valid_but_refused_by_player={p: sum(g["valid_ne_receipt_ok"] for g in report["catalog"] if g["label"] == p)
                                             for p in sorted({g["label"] for g in report["catalog"] if g["valid_ne_receipt_ok"]})},
        catalog_dhz_bytes=sum(f["dhz_bytes"] for f in report["catalog_files"]),
        catalog_json_bytes=sum(f["json_bytes"] for f in report["catalog_files"]),
        catalog_index_bytes=(cat / "index.json").stat().st_size,
        highlight_json_bytes=sum(f["json_bytes"] for f in report["highlight_files"]),
        highlight_index_bytes=(hl / "index.json").stat().st_size,
        outcomes_catalog={o: sum(g["outcome"] == o for g in report["catalog"]) for o in sorted({g["outcome"] for g in report["catalog"]})})
    report["all_ok"] = not report["problems"] and not report["totals"]["games_failed"]
    (WORK / "checks").mkdir(exist_ok=True)
    (WORK / "checks/verify.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["totals"], indent=1))
    print("VERIFY", "PASS" if report["all_ok"] else "FAIL", report["problems"][:10],
          [(g["id"], g["fails"]) for g in games if g["fails"]][:10])
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
