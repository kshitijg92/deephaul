"""Step 2: the Round 2 catalog.  Game 1 of every leaderboard player on each of the 16 Round 2 maps (144 games).

Source list: results_packet/figures.json -> outcomes.games, rows with game == 1 (folder, tag, seed, map, label, id,
summary_line).  Output, in the format of site/replays/ (one .dhz per map, all players of that map inside):
  watch_r2/replays_r2/mapNN_<seed>.dhz   gzip(level 9, mtime 0) of {"seed","map","games":{<id>:{player,frames,haul,
                                      outcome,ticks,calls}}}; frames = i, action, valid, error, tick, pos, fuel,
                                      hull, credits, cargo, tiers, outcome   (NO notes key: public mode)
  watch_r2/replays_r2/index.json         like site/replays/index.json plus "round" and "game"; player = packet label
Every game is re-played through the engine while it is built; any mismatch with its log or summary row aborts.

usage: python -B tools/build_r2.py [--packet DIR] [--out DIR]
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dhlib as L  # noqa: E402

WORK = HERE.parent
ROUND = "Round 2"          # the packet's own spelling (figures.json race.rows[].round)


def select(packet):
    fig = json.loads((packet / "figures.json").read_text())
    order = [r["id"] for r in fig["outcomes"]["rows"] if r["group"] == "leaderboard"]     # leaderboard order
    games = [g for g in fig["outcomes"]["games"] if g["game"] == 1]
    assert len(order) == 9 and len(games) == 144, (len(order), len(games))
    assert {g["id"] for g in games} == set(order)
    maps = {}
    for g in games:
        maps.setdefault(g["map"], {})[g["id"]] = g
    assert sorted(maps) == list(range(1, 17)) and all(len(v) == 9 for v in maps.values())
    for m, by in maps.items():
        assert len({g["seed"] for g in by.values()}) == 1, f"map {m}: players disagree on the seed"
    labels = {i: {g["label"] for g in games if g["id"] == i} for i in order}
    assert all(len(v) == 1 for v in labels.values())
    return order, maps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packet", type=Path, default=L.PACKET)
    ap.add_argument("--out", type=Path, default=WORK / "replays_r2")
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(WORK):
        ap.error("output must be under watch_r2/")
    out.mkdir(parents=True, exist_ok=True)
    (WORK / "checks").mkdir(exist_ok=True)
    order, maps = select(args.packet)
    r2_seeds = [int(x) for x in (L.PILOT / "R2/seeds.txt").read_text().split()]
    index, built, inputs = [], [], {}
    for m in range(1, 17):
        seed = next(iter(maps[m].values()))["seed"]
        assert int(seed) == r2_seeds[m - 1], f"map {m}: seed is not line {m} of R2/seeds.txt"
        games = {}
        for pid in order:
            g = maps[m][pid]
            line, row = L.summary_row(g["folder"], g["tag"], g["summary_line"])
            assert str(row["seed"]) == seed and row.get("variant") == "fog" and row.get("rules_version") == L.RULES_VERSION
            assert (row.get("hint") or None) is None, "advice-note arm in the leaderboard cohort"
            for k in ("haul", "outcome", "ticks", "calls"):
                assert row[k] == g[k], f"{g['tag']}: packet {k} {g[k]} != summary row {row[k]}"
            rep = L.replay(g["folder"], g["tag"], seed, row)          # aborts on any mismatch
            games[pid] = dict(player=g["label"], **rep)
            log = L.PILOT / g["folder"] / f"{g['tag']}.calls.jsonl"
            inputs[f"{g['folder']}/{log.name}"] = L.sha256_file(log)
            last = rep["frames"][-1]
            built.append(dict(map=m, seed=seed, id=pid, label=g["label"], folder=g["folder"], tag=g["tag"],
                              summary_line=line, frames=len(rep["frames"]), outcome=rep["outcome"], haul=rep["haul"],
                              ticks=rep["ticks"], pos=last["pos"]))
        name = f"map{m:02d}_{seed}"
        js = L.map_file(seed, m, games)
        gz = L.dhz(js)
        (out / f"{name}.dhz").write_bytes(gz)
        index.append(dict(round=ROUND, game=1, map=m, seed=seed, file=f"{name}.json",
                          results={k: dict(player=v["player"], outcome=v["outcome"], haul=v["haul"]) for k, v in games.items()}))
        print(f"{name}.dhz  9 games  {sum(len(v['frames']) for v in games.values())} frames  "
              f"{len(js)} -> {len(gz)} bytes", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (WORK / "checks/r2_build.json").write_text(json.dumps(dict(
        packet=str(args.packet), figures_sha256=L.sha256_file(args.packet / "figures.json"),
        games=built, call_logs_sha256=inputs), indent=1) + "\n")
    print(f"built {len(built)} games in {len(index)} files -> {out}")


if __name__ == "__main__":
    main()
