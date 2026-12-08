"""Leak check: a replay may hold only public observations and typed actions.

For every file in watch_r2/replays_r2 and watch_r2/highlight_replays_r2 (and both index.json files):
  A. structure   exact key sets; every value is a number, a boolean, null, or a string from a closed vocabulary
                 (seed digits, the packet's player labels, outcome / error / action enums, UDLR sequences, plan ids,
                 and for highlight headers folder / tag / model id / effort / "Round N[, game N]").  Every non-null
                 action is also validated against the engine's own action schema (additionalProperties: false).
                 All distinct strings are listed in the report: there is no free text to find.
  B. keys        the raw text must not contain "notes", "journal", "reason", "reasoning", "thinking", "raw", "meta",
                 nor any hidden-map / observation key ("terrain", "ore", "hazard", ...).
  C. notes grep  the game's log is read for `notes` (and `notes_written` / `journal` if the log has them); each distinct
                 note, and each of its lines / sentences of 3+ words, is searched for in the replay (raw JSON text,
                 JSON-escaped form, and the decoded strings; case-insensitive).
  D. reason grep the receipt `reason` of a rejected reply is one of 18 fixed harness phrases
                 (deephaul/harness/reasons.py); all 18 causes are searched for in every replay.  For games whose
                 player is not a closed model (the scripted bot; the open-weight models DeepSeek and GLM) the log's
                 `reason` values and, for the open-weight models, `meta.reasoning_text` (line / sentence fragments)
                 are read and searched for too.
                 CLOSED MODELS: `reason`, `raw` and everything under `meta` are never decoded (lexical skip).
  E. scan        the personal-data / key-material patterns of pilot/make_play_package.py.
No note or reasoning text is printed or stored: a hit is reported as file + sha1 + length of the needle.
Writes watch_r2/checks/leak.json.      usage: python -B tools/leak_check.py [--packet DIR]
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import projjson  # noqa: E402

WORK = HERE.parent
import os  # noqa: E402
WT = next(p for p in Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file())  # the repo root
PILOT = Path(os.environ.get("DH_RUNS") or WT / "runs_build" / "pilot")
PACKET = HERE.parents[1]  # the results packet folder that holds watch_r2/
sys.path.insert(0, str(WT))
from deephaul.core import engine  # noqa: E402
from deephaul.schemas.validate import validate_action  # noqa: E402
from deephaul.harness.reasons import CAUSES, PHRASES  # noqa: E402   (source code constants, not log content)

FRAME_KEYS = ["i", "action", "valid", "error", "tick", "pos", "fuel", "hull", "credits", "cargo", "tiers", "outcome"]
GAME_KEYS = ["player", "frames", "haul", "outcome", "ticks", "calls"]
HL_KEYS = ["seed", "folder", "tag", "model", "effort", "hint", "rules_version", "player", "arm"] + GAME_KEYS[1:]
OUTCOMES = {"running", "arrived", "destroyed", "stranded", "timeout", "call_cap", "abandoned", "invalid_streak"}
ERRORS = {"episode_over", "bad_action", "not_available", "not_at_base", "tier_max", "item_max", "already_owned",
          "no_item", "not_owned", "already_active", "insufficient_cargo", "nothing_to_sell", "already_full",
          "insufficient_credits", "insufficient_fuel", "blocked", "stale_plan", "unreachable", "budget",
          "recall_limit"}                                                    # deephaul/core/types.py Error
ACTION_STR = {"type": {"moves", "move_to", "return_to_base", "scan", "sell", "buy", "use", "jettison", "end_run", "switch_bit"},
              "item": {"tank", "hull", "hold", "shield", "scanner", "comb", "punch", "auger", "fuel_cell", "repair_kit",
                       "charge", "recall", "refuel", "repair"},
              "bit": {"stock", "comb", "punch", "auger"}, "dir": set("UDLR"), "objective": {"fuel", "ticks"}}
ACTION_KEYS = {"type", "seq", "x", "y", "qty", "confirm", "avoid_flagged", "item", "items", "bit", "dir", "objective", "plan_id"}
SEQ = re.compile(r"[UDLR]{1,64}")
PLAN = re.compile(r"p-[0-9]{4,5}")
FORBIDDEN = ['"notes', '"journal', '"reason', '"thinking', '"raw"', '"meta"', '"terrain', '"known_terrain', '"ore"',
             '"ores"', '"hazard', '"hz"', '"events"', '"learned"', '"last_receipt"', '"prompt', '"usage"', "reveal"]
PATTERNS = [rb"/home/", rb"C:\\\\Users", rb"C:/Users", rb"/tmp/claude", rb"sk-ant",
            rb"sk-proj", rb"sk-or-", rb"DH_[A-Z]+_API", rb"API_KEY", rb"Bearer ", rb"\.secrets", rb"api\.env",
            rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}", rb"req_[A-Za-z0-9]{8,}"]   # make_play_package.py PATTERNS
PATTERNS += [p.strip().encode() for p in os.environ.get("DH_LEAK_PATTERNS", "").split(",") if p.strip()]
SPLIT = re.compile(r"[\n\r.;!?]+")
CFG = engine.make_config(variant="fog", rules_version="dh-0.3")


def is_int(v):
    return type(v) is int


class Census:
    def __init__(self):
        self.values = {}
        self.problems = []
        self.actions = 0

    def add(self, cls, s):
        self.values.setdefault(cls, {}).setdefault(s, 0)
        self.values[cls][s] += 1

    def bad(self, where, what):
        if len(self.problems) < 50:
            self.problems.append(f"{where}: {what}")


def check_game(g, where, labels, cen):
    if g["player"] not in labels:
        cen.bad(where, f"player label {g['player']!r} is not a packet label")
    cen.add("player label", g["player"])
    if not (is_int(g["haul"]) and is_int(g["ticks"]) and is_int(g["calls"])) or g["outcome"] not in OUTCOMES:
        cen.bad(where, "game result fields")
    cen.add("outcome", g["outcome"])
    for fr in g["frames"]:
        w = f"{where} call {fr.get('i')}"
        if list(fr) != FRAME_KEYS:
            cen.bad(w, f"frame keys {list(fr)}")
            continue
        ok = (is_int(fr["i"]) and type(fr["valid"]) is bool and all(is_int(fr[k]) for k in ("tick", "fuel", "hull", "credits"))
              and type(fr["pos"]) is list and len(fr["pos"]) == 2 and all(is_int(v) for v in fr["pos"])
              and 0 <= fr["pos"][0] < 32 and 0 <= fr["pos"][1] < 120
              and type(fr["cargo"]) is list and len(fr["cargo"]) == 6 and all(is_int(v) for v in fr["cargo"])
              and type(fr["tiers"]) is list and len(fr["tiers"]) == 5 and all(is_int(v) for v in fr["tiers"]))
        if not ok:
            cen.bad(w, "a frame field is not the expected number / list of numbers")
        if fr["outcome"] not in OUTCOMES:
            cen.bad(w, "outcome")
        cen.add("outcome", fr["outcome"])
        if fr["error"] is not None:
            if fr["error"] not in ERRORS:
                cen.bad(w, "error is not an engine error code")
            cen.add("error code", fr["error"])
        a = fr["action"]
        if a is None:
            if fr["valid"]:
                cen.bad(w, "null action on a valid reply")
            continue
        cen.actions += 1
        if type(a) is not dict or not set(a) <= ACTION_KEYS or validate_action(a, CFG) is not None:
            cen.bad(w, "action fails the engine's action schema")
            continue
        for k, v in a.items():
            if type(v) is str:
                if k in ACTION_STR:
                    if v not in ACTION_STR[k]:
                        cen.bad(w, f"action.{k} value outside its enum")
                    cen.add(f"action.{k}", v)
                elif k == "seq":
                    if not SEQ.fullmatch(v):
                        cen.bad(w, "seq is not [UDLR]{1,64}")
                    cen.add("action.seq", v)
                elif k == "plan_id":
                    if not PLAN.fullmatch(v):
                        cen.bad(w, "plan_id pattern")
                    cen.add("action.plan_id", v)
                else:
                    cen.bad(w, f"unexpected string in action.{k}")
            elif type(v) is dict:
                if k != "items" or not all(o in "hctaqn" and len(o) == 1 and is_int(n) for o, n in v.items()):
                    cen.bad(w, "items")
            elif not (is_int(v) or type(v) is bool):
                cen.bad(w, f"action.{k} type")


def strings_in(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(k)
            strings_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            strings_in(v, out)


def fragments(text):
    out = set()
    t = text.strip()
    if len(t) >= 8:
        out.add(t)
    for part in SPLIT.split(text):
        p = part.strip()
        if len(p) >= 12 and p.count(" ") >= 2:
            out.add(p)
    return out


def needles_of(folder, tag, readable_reason, open_weight):
    """(notes needles, reason needles, reasoning needles, counts) for one game's log."""
    fields = {"notes": True, "notes_written": True, "journal": True}
    if readable_reason:
        fields["reason"] = True
    if open_weight:
        fields["meta"] = {"reasoning_text": True}
    notes, reasons, reasoning = set(), set(), set()
    n_rows = n_notes = n_reason = n_reasoning = n_other = 0
    with open(PILOT / folder / f"{tag}.calls.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = projjson.project(line, fields)
            n_rows += 1
            for k in ("notes", "notes_written", "journal"):
                if isinstance(r.get(k), str) and r[k].strip():
                    n_notes += k == "notes"
                    n_other += k != "notes"
                    notes |= fragments(r[k])
            if isinstance(r.get("reason"), str) and r["reason"].strip():
                n_reason += 1
                reasons |= fragments(r["reason"])
            rt = (r.get("meta") or {}).get("reasoning_text") if open_weight else None
            if isinstance(rt, str) and rt.strip():
                n_reasoning += 1
                reasoning |= fragments(rt)
    return notes, reasons, reasoning, dict(log_rows=n_rows, rows_with_notes=n_notes, rows_with_journal_or_notes_written=n_other,
                                           rows_with_reason_read=n_reason,
                                           rows_with_reasoning_read=n_reasoning)


def search(needles, raw_lower, decoded_lower):
    hits = []
    for n in needles:
        low = n.lower()
        esc = json.dumps(n)[1:-1].lower()
        if low in decoded_lower or low in raw_lower or (esc != low and esc in raw_lower):
            hits.append(dict(sha1=hashlib.sha1(n.encode()).hexdigest()[:12], chars=len(n)))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", type=Path, default=PACKET)
    args = ap.parse_args()
    fig = json.loads((args.packet / "figures.json").read_text())
    prow = {(g["map"], g["id"]): g for g in fig["outcomes"]["games"] if g["game"] == 1}
    labels = {g["label"] for g in fig["outcomes"]["games"]} | {r["label"] for r in fig["outcomes"]["rows"]}
    openw = {r["name"]: bool(r.get("open_weight")) for r in fig["open_weight"]["rows"]}
    closed = {r["name"]: bool(r.get("closed")) for r in fig["open_weight"]["rows"]}
    cen = Census()
    files, all_notes, all_reason, all_reasoning = [], set(), set(), set()
    phrase_needles = set(CAUSES.values()) | set(PHRASES.values())

    def one_file(path, raw_text, doc, games):
        """games: [(where, game dict, folder, tag, label)]"""
        strs = []
        strings_in(doc, strs)
        raw_lower, decoded_lower = raw_text.lower(), "\n".join(strs).lower()
        rec = dict(file=str(path.relative_to(WORK)), games=len(games), bytes=path.stat().st_size,
                   forbidden_key_hits=[k for k in FORBIDDEN if k.lower() in raw_lower],
                   pattern_hits=[p.decode() for p in PATTERNS if re.search(p, raw_text.encode(), re.I)],
                   harness_reason_phrase_hits=len(search(phrase_needles, raw_lower, decoded_lower)),
                   notes_needles=0, notes_hits=[], reason_needles=0, reason_hits=[], reasoning_needles=0, reasoning_hits=[],
                   logs=[])
        for where, g, folder, tag, label in games:
            check_game(g, where, labels, cen)
            is_closed = closed.get(label, True)            # unknown -> treated as closed: nothing extra is decoded
            is_open = openw.get(label, False)
            notes, reasons, reasoning, counts = needles_of(folder, tag, readable_reason=not is_closed, open_weight=is_open)
            rec["notes_needles"] += len(notes)
            rec["reason_needles"] += len(reasons)
            rec["reasoning_needles"] += len(reasoning)
            rec["notes_hits"] += search(notes, raw_lower, decoded_lower)
            rec["reason_hits"] += search(reasons, raw_lower, decoded_lower)
            rec["reasoning_hits"] += search(reasoning, raw_lower, decoded_lower)
            rec["logs"].append(dict(game=where, log=f"{folder}/{tag}.calls.jsonl", label=label,
                                    player_class="open-weight" if is_open else "closed" if is_closed else "scripted",
                                    reason_field="read" if not is_closed else "never decoded",
                                    reasoning_text="read" if is_open else "never decoded", **counts))
            all_notes.update(notes); all_reason.update(reasons); all_reasoning.update(reasoning)
        files.append(rec)
        hits = len(rec["notes_hits"]) + len(rec["reason_hits"]) + len(rec["reasoning_hits"])
        print(f"{rec['file']}: needles notes {rec['notes_needles']} reason {rec['reason_needles']} reasoning "
              f"{rec['reasoning_needles']} -> hits {hits}; forbidden keys {len(rec['forbidden_key_hits'])}; "
              f"patterns {len(rec['pattern_hits'])}", flush=True)

    for path in sorted((WORK / "replays_r2").glob("*.dhz")):
        raw = gzip.decompress(path.read_bytes()).decode("ascii")
        d = json.loads(raw)
        if list(d) != ["seed", "map", "games"] or not d["seed"].isdigit() or not is_int(d["map"]):
            cen.bad(path.name, "top-level keys")
        cen.add("seed", d["seed"])
        games = []
        for pid, g in d["games"].items():
            if list(g) != GAME_KEYS:
                cen.bad(path.name, f"{pid}: game keys")
            cen.add("player id (key)", pid)
            p = prow[(d["map"], pid)]
            games.append((f"map{d['map']:02d}/{pid}", g, p["folder"], p["tag"], g["player"]))
        one_file(path, raw, d, games)
    for path in sorted((WORK / "highlight_replays_r2").glob("*.json")):
        if path.name == "index.json":
            continue
        raw = path.read_text(encoding="ascii")
        d = json.loads(raw)
        ok = (list(d) == HL_KEYS and d["seed"].isdigit() and re.fullmatch(r"[A-Za-z0-9_]+", d["folder"])
              and re.fullmatch(r"[A-Za-z0-9_.\-]+", d["tag"]) and re.fullmatch(r"[a-z0-9_./\-]+", d["model"])
              and d["effort"] in ("low", "medium", "high", "xhigh") and d["hint"] is None and d["rules_version"] == "dh-0.3"
              and re.fullmatch(r"Round [12](, game [12])?", d["arm"]))
        if not ok:
            cen.bad(path.name, "highlight header")
        for k in ("seed", "folder", "tag", "model", "effort", "rules_version", "arm"):
            cen.add("highlight header " + k, d[k])
        one_file(path, raw, d, [(path.name[:-5], d, d["folder"], d["tag"], d["player"])])

    # the two index files: every note / reasoning needle of every log above is searched for in them as well
    index_checks = []
    for path in (WORK / "replays_r2/index.json", WORK / "highlight_replays_r2/index.json"):
        raw = path.read_text(encoding="utf-8")
        strs = []
        strings_in(json.loads(raw), strs)
        rl, dl = raw.lower(), "\n".join(strs).lower()
        index_checks.append(dict(file=str(path.relative_to(WORK)), bytes=path.stat().st_size,
                                 forbidden_key_hits=[k for k in FORBIDDEN if k.lower() in rl and k != "reveal"],
                                 pattern_hits=[p.decode() for p in PATTERNS if re.search(p, raw.encode(), re.I)],
                                 notes_hits=search(all_notes, rl, dl), reason_hits=search(all_reason | phrase_needles, rl, dl),
                                 reasoning_hits=search(all_reasoning, rl, dl)))

    census = {}
    for cls, vals in sorted(cen.values.items()):
        if cls in ("action.seq", "action.plan_id"):
            census[cls] = dict(distinct=len(vals), uses=sum(vals.values()), longest=max(map(len, vals)),
                               all_match="[UDLR]{1,64}" if cls == "action.seq" else "p-[0-9]{4,5}")
        else:
            census[cls] = dict(sorted(vals.items()))
    totals = dict(
        files=len(files), games=sum(f["games"] for f in files), actions_schema_validated=cen.actions,
        structure_problems=len(cen.problems),
        forbidden_key_hits=sum(len(f["forbidden_key_hits"]) for f in files),
        pattern_hits=sum(len(f["pattern_hits"]) for f in files),
        notes_needles=sum(f["notes_needles"] for f in files), notes_hits=sum(len(f["notes_hits"]) for f in files),
        log_rows=sum(l["log_rows"] for f in files for l in f["logs"]),
        log_rows_with_notes=sum(l["rows_with_notes"] for f in files for l in f["logs"]),
        log_rows_with_journal_or_notes_written=sum(l["rows_with_journal_or_notes_written"] for f in files for l in f["logs"]),
        reason_values_needles=sum(f["reason_needles"] for f in files), reason_hits=sum(len(f["reason_hits"]) for f in files),
        harness_reason_phrases=len(phrase_needles), harness_reason_phrase_hits=sum(f["harness_reason_phrase_hits"] for f in files),
        reasoning_needles=sum(f["reasoning_needles"] for f in files), reasoning_hits=sum(len(f["reasoning_hits"]) for f in files),
        logs_closed_reason_never_decoded=sum(l["player_class"] == "closed" for f in files for l in f["logs"]),
        logs_open_weight_reasoning_read=sum(l["player_class"] == "open-weight" for f in files for l in f["logs"]),
        logs_scripted=sum(l["player_class"] == "scripted" for f in files for l in f["logs"]),
        index_hits=sum(len(i["notes_hits"]) + len(i["reason_hits"]) + len(i["reasoning_hits"]) + len(i["forbidden_key_hits"])
                       + len(i["pattern_hits"]) for i in index_checks))
    clean = not (totals["structure_problems"] or totals["forbidden_key_hits"] or totals["pattern_hits"] or totals["notes_hits"]
                 or totals["reason_hits"] or totals["harness_reason_phrase_hits"] or totals["reasoning_hits"])
    report = dict(all_clean=clean, totals=totals, structure_problems=cen.problems, string_census=census,
                  index_files=index_checks, files=files)
    (WORK / "checks").mkdir(exist_ok=True)
    (WORK / "checks/leak.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(totals, indent=1))
    for i in index_checks:
        print(i["file"], {k: (len(v) if isinstance(v, list) else v) for k, v in i.items() if k != "file"})
    print("LEAK CHECK", "CLEAN" if clean else "HITS", cen.problems[:5])
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
