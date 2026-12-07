"""Write a race file for the landing page: two (or more) recorded games on one site map, replayed through the exported
engine copy.

usage: python -I -B race.py --engine DIR --replays DIR --out FILE MAP_NUMBER PLAYER [PLAYER ...]
  PLAYER is a key of the map's replay (codex, opus, fable, bot), e.g.  race.py ... 15 opus fable

This is the landing trial's tools/make_race.py (the five archived copies are the same file) with its two inputs as
arguments instead of the old game site folder; the output is byte for byte the file it wrote.
Fog rule: the file holds only what each player had seen (the engine's known_terrain and found ore at each turn), never the
hidden map, so the page cannot draw a tile the player had not seen. Known terrain is diff-encoded per turn.
Per player: turns [[tick, x, y, credits], ...] as the player saw them BEFORE each call, then one closing entry for the end
state; k0 = the 120 known rows before the first call; kd[i] = cells that changed after call i: flat [index, glyph, ...]
with index = y*32 + x; ore0 / ore[i] = found ore before the first call / after call i, as [x, y, letter] (full lists; small).
Model notes and reasoning are not exported: those are findings the experiment side writes up."""
import argparse
import gzip
import json
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--engine", required=True, help="folder with play_adapter.py and deephaul/ (the export's engine/)")
ap.add_argument("--replays", required=True, help="folder with index.json and mapNN_<seed>.dhz (the export's replays/)")
ap.add_argument("--out", required=True)
ap.add_argument("map", type=int)
ap.add_argument("players", nargs="+")
args = ap.parse_args()
sys.path.insert(0, args.engine)
import play_adapter as A  # noqa: E402

mapno, players = args.map, args.players
index = json.load(open(os.path.join(args.replays, "index.json")))
entry = next(m for m in index if m["map"] == mapno)
d = json.loads(gzip.decompress(open(os.path.join(args.replays, entry["file"].replace(".json", ".dhz")), "rb").read()))


def run(key):
    g = d["games"][key]
    state, obs = A.new_game(int(d["seed"]))
    flat = lambda rows: "".join(rows)  # noqa: E731
    k0 = obs["known_terrain"]; prev = flat(k0); ore0 = [list(o) for o in obs["ores"]]
    turns, kd, ores = [], [], []
    for fr in g["frames"]:
        st = obs["status"]
        turns.append([st["tick"], st["pos"][0], st["pos"][1], st["credits"]])
        try:
            state, receipt, obs = A.act(state, fr["action"])
        except Exception:      # an invalid recorded action: the engine refuses it, as it did in the game
            pass
        now = flat(obs["known_terrain"])
        ch = []
        for i, (a, b) in enumerate(zip(prev, now)):
            if a != b: ch += [i, b]
        kd.append(ch); prev = now
        ores.append([list(o) for o in obs["ores"]])
        if obs["status"]["outcome"] != "running":
            break
    fs = obs["status"]
    turns.append([fs["tick"], fs["pos"][0], fs["pos"][1], fs["credits"]])
    assert g["outcome"] == fs["outcome"] and g["haul"] == (fs["credits"] if fs["outcome"] == "arrived" else 0), (key, g["outcome"], g["haul"], fs["outcome"], fs["credits"])
    return dict(key=key, player=g["player"], outcome=fs["outcome"], haul=g["haul"], end_tick=fs["tick"], calls=len(kd),
                turns=turns, k0=k0, kd=kd, ore0=ore0, ore=ores)


# `source` keeps the wording of the deployed file (the site path of the replay and of the engine adapter)
data = dict(map=mapno, seed=str(d["seed"]), width=32, height=120, tick_budget=3000,
            source=f"site/replays/{entry['file'].replace('.json', '.dhz')} replayed through site/engine/play_adapter.py",
            players=[run(p) for p in players])
os.makedirs(os.path.dirname(args.out), exist_ok=True)
open(args.out, "w").write(json.dumps(data, separators=(",", ":")))
print("race", mapno, " ".join(f"{p['key']} {p['outcome']} {p['haul']}" for p in data["players"]))
