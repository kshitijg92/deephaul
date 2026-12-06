"""Step 3: replays for the highlight-card games.

Cards read (titles and pointers only; a card's body and quote are never copied):
  results_packet/findings.json           highlights.cards (3) and highlights._alternates (3)
  results_packet/highlight_card_*.json   (3)
A card names its game by `_open` {folder, tag, seed, map, game, calls, key_call}; cards without `_open` name summary
rows in `_source` ("runs_build/pilot/<folder>/summary.jsonl:<line> [and :<line>]").

Output, in the format of site/highlight_replays/ (make_highlight_package.py) minus notes and journal:
  watch_r2/highlight_replays_r2/<folder>__<tag>.json   {"seed","folder","tag","model","effort","hint","rules_version",
                                                     "player","arm","frames","haul","outcome","ticks","calls"}
  watch_r2/highlight_replays_r2/index.json             keyed by card title
usage: python -B tools/build_highlights.py [--packet DIR] [--out DIR] [--catalog DIR]
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dhlib as L  # noqa: E402
from prove_r1 import SEEDS as R1_SEEDS  # noqa: E402

WORK = HERE.parent
SRC = re.compile(r"runs_build/pilot/([A-Za-z0-9_]+)/summary\.jsonl:(\d+)(?: and :(\d+))?")


def model_names(fig):
    """summary-row model id -> the packet's display name, learned from the packet's own game rows."""
    names = {}
    rows = {}
    for g in fig["outcomes"]["games"]:
        key = (g["folder"], g["tag"])
        if g["folder"] not in rows:
            rows[g["folder"]] = {r["tag"]: r for _, r in L.summary_rows(g["folder"])}
        slug = rows[g["folder"]][g["tag"]]["model"]
        assert names.setdefault(slug, g["model"]) == g["model"], (slug, key)
    return names


def cards_of(packet):
    f = json.loads((packet / "findings.json").read_text())
    out = []
    for i, c in enumerate(f["highlights"]["cards"]):
        out.append((f"findings.json highlights.cards[{i}]", c))
    for i, c in enumerate(f["highlights"]["_alternates"]):
        out.append((f"findings.json highlights._alternates[{i}]", c))
    for p in sorted(packet.glob("highlight_card_*.json")):
        out.append((p.name, json.loads(p.read_text())))
    return out


def games_of(card):
    """[(folder, tag-or-None, summary_line-or-None, calls, key_call)] named by a card."""
    o = card.get("_open")
    if o:
        return [(o["folder"], o["tag"], None, o.get("calls"), o.get("key_call"))]
    m = SRC.search(card.get("_source") or "")
    if not m:
        raise SystemExit(f"card {card['title']!r}: no _open block and no summary row in _source")
    turn = (card.get("watch") or {}).get("turn")
    return [(m.group(1), None, int(n), None, turn) for n in m.groups()[1:] if n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packet", type=Path, default=L.PACKET)
    ap.add_argument("--out", type=Path, default=WORK / "highlight_replays_r2")
    ap.add_argument("--catalog", type=Path, default=WORK / "replays_r2")
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(WORK):
        ap.error("output must be under watch_r2/")
    out.mkdir(parents=True, exist_ok=True)
    fig = json.loads((args.packet / "figures.json").read_text())
    names = model_names(fig)
    r2_seeds = [int(x) for x in (L.PILOT / "R2/seeds.txt").read_text().split()]
    packet_game = {(g["folder"], g["tag"]): g for g in fig["outcomes"]["games"]}
    catalog = {(r["map"], pid): r["file"] for r in json.loads((args.catalog / "index.json").read_text())
               for pid in r["results"]}
    site_r1 = {(m["map"], k): m["file"] for m in json.loads((L.SITE / "replays/index.json").read_text())
               for k in m["results"]}
    site_keys = {"gpt-6.2-astra": "codex", "claude-opus-5-5": "opus", "claude-fable-5-2": "fable"}
    third = json.loads((args.packet / "landing_decisions.json").read_text()).get("third_card", {})

    index = {"_about": "Keyed by card title. Each game: where its replay file is, the call range and key call the card "
                       "names (key_call = the Watch page's turn number), and the replayed result. No card body, quote, "
                       "note or reasoning text is copied here. Replay files: same fields as site/highlight_replays/*.json "
                       "minus notes and journal."}
    done, built = {}, []
    for source, card in cards_of(args.packet):
        title = card["title"]
        assert title not in index, f"two cards share the title {title!r}"
        entry = dict(kind=card.get("kind"), model=card.get("model"), where=card.get("where"), listed_in=source, games=[])
        for folder, tag, line, calls, key_call in games_of(card):
            if tag is None:
                row = dict(L.summary_rows(folder))[line]
                tag = row["tag"]
            line, row = L.summary_row(folder, tag, line)          # must be the last row for the tag
            seed = int(row["seed"])
            assert row.get("variant") == "fog" and row.get("rules_version") == L.RULES_VERSION and not row.get("hint")
            if seed in R1_SEEDS:
                rnd, mapno, game = "Round 1", R1_SEEDS.index(seed) + 1, None
            else:
                rnd, mapno = "Round 2", r2_seeds.index(seed) + 1
                game = (card.get("_open") or {}).get("game") or packet_game[(folder, tag)]["game"]
            pg = packet_game.get((folder, tag))
            label = pg["label"] if pg else f"{names[row['model']]} ({row['think']})"
            assert label in card["model"], f"{title!r}: built label {label!r} is not in the card's model {card['model']!r}"
            assert f"{rnd} · Map {mapno}" in card["where"], f"{title!r}: {rnd} map {mapno} vs card {card['where']!r}"
            name = f"{folder}__{tag}.json"
            if (folder, tag) not in done:
                rep = L.replay(folder, tag, seed, row)            # aborts on any mismatch with the log / summary row
                arm = rnd + (f", game {game}" if game else "")
                (out / name).write_bytes(L.compact(dict(
                    seed=str(seed), folder=folder, tag=tag, model=row["model"], effort=row.get("think"),
                    hint=row.get("hint"), rules_version=row.get("rules_version"), player=label, arm=arm, **rep)))
                done[(folder, tag)] = rep
                built.append(dict(file=name, folder=folder, tag=tag, summary_line=line, seed=str(seed), label=label,
                                  frames=len(rep["frames"]), outcome=rep["outcome"], haul=rep["haul"], ticks=rep["ticks"],
                                  pos=rep["frames"][-1]["pos"],
                                  call_log_sha256=L.sha256_file(L.PILOT / folder / f"{tag}.calls.jsonl")))
            rep = done[(folder, tag)]
            n = len(rep["frames"])
            if calls:
                assert 1 <= calls[0] <= calls[1] <= n, (title, calls, n)
            if key_call is not None:
                assert 1 <= key_call <= n, (title, key_call, n)
            g = dict(label=label, round=rnd, map=mapno, game=game, seed=str(seed), folder=folder, tag=tag, file=name,
                     frames=n, outcome=rep["outcome"], haul=rep["haul"], ticks=rep["ticks"], pos=rep["frames"][-1]["pos"],
                     calls=calls, key_call=key_call, r2_catalog=None, site_r1_catalog=None)
            if pg and pg["game"] == 1 and (mapno, pg["id"]) in catalog and rnd == "Round 2":
                cat = json.loads(gzip.decompress((args.catalog / catalog[(mapno, pg["id"])].replace(".json", ".dhz")).read_bytes()))
                assert cat["games"][pg["id"]]["frames"] == rep["frames"], "highlight copy differs from the catalog copy"
                g["r2_catalog"] = dict(file=catalog[(mapno, pg["id"])], player=pg["id"])
            if rnd == "Round 1" and folder == "R1v03" and row.get("think") == "high" and (mapno, site_keys.get(row["model"])) in site_r1:
                g["site_r1_catalog"] = dict(file=site_r1[(mapno, site_keys[row["model"]])], player=site_keys[row["model"]],
                                            note="already on the site (that copy carries the model's notes)")
            entry["games"].append(g)
        index[title] = entry
        print(f"{title!r:44} {source:42} " + "; ".join(f"{g['label']} {g['round']} map {g['map']} -> {g['outcome']} "
              f"{g['haul']} @ {g['ticks']}" for g in entry["games"]), flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (WORK / "checks").mkdir(exist_ok=True)
    (WORK / "checks/highlights_build.json").write_text(json.dumps(dict(
        packet=str(args.packet), inputs_sha256={p.name: L.sha256_file(p) for p in
                                                [args.packet / "findings.json", args.packet / "landing_decisions.json",
                                                 *sorted(args.packet.glob("highlight_card_*.json"))]},
        games=built), indent=1) + "\n")
    print(f"{len(index) - 1} card titles, {len(built)} replay files -> {out}")


if __name__ == "__main__":
    main()
