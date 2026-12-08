"""Decision-replay exam. Re-asks a model at decision points rebuilt exactly from its
own logged games (replay_decisions.py), with one value of the observation changed, against interleaved re-asks of the
unchanged prompt.

  S1 shopping: the first call of the first base visit after the game's first accepted sale at which the next shield
            tier was affordable at the start of the visit and no shield was bought during the visit. The request is
            replaced by a planning question: which purchases before leaving base. Conditions: C unchanged, M credits
            + 2,000, T tick + 800 (capped at 2,500). Outcome: the plan includes a shield.
  S2 final departure: the last call that starts at base in an arrived game. Planning question: will you return to
            base at least once more before the final trip to the depot. Conditions: C unchanged, I tick - 1,000 (at
            least 100). Outcome: true.
  Control (only with --conds): N the model's notes block emptied, clock unchanged;
            NI notes emptied and tick - 1,000. Everything else in the prompt is byte-identical to C (HISTORY holds game
            receipts only, never the model's notes).
Per state: 3 re-asks of each condition, interleaved (C,M,T or C,I, repeated; with --conds, in that order). Empty, "API Error" and errored replies are
retried (up to 2 times) and never scored; a quota stop ends the run.

usage: replay_exam.py run PILOTDIR/SUBDIR MODEL RULES OUT.jsonl [--reps 3] [--max-states N] [--strata S1,S2]
                              [--think high] [--hint STEM] [--conds C,I,N,NI]
  --think picks the games played at that effort and re-asks at the same effort (default high);
  --hint picks the games played with that hint (default none); the rebuilt prompts include it (replay_decisions).
       replay_exam.py table OUT.jsonl"""
import argparse
import copy
import json
import re
import sys
import time
from math import comb
from pathlib import Path

import replay_decisions as RD
RP = RD.RP

SHIELD_PRICE = (0, 350, 700, 180, 220)   # tier prices, RULES_dh03.md (tiers line); index = tier bought
BASE_COLS = range(12, 20)                # base services occupy columns 12-19 of row 0
SHOP_Q = (b"This is a planning question, not a turn: nothing is executed and no call is counted. Which items will you "
          b"buy before you next leave the base zone? Reply with one JSON object with the key purchases (a list of item "
          b"names as used in buy actions, empty if none) and nothing else.")
PLAN_Q = (b"This is a planning question, not a turn: nothing is executed and no call is counted. Will you return to "
          b"the base zone at least once more before your final trip to the depot at row 119? Reply with one JSON "
          b"object with the key return_to_base_again (true or false) and nothing else.")
SV_SEEDS = None


def at_base(rec):
    return rec["pos"][1] == 0 and rec["pos"][0] in BASE_COLS


def states_of(d, row):
    """(stratum, call index) pairs for one game."""
    C = [json.loads(l) for l in open(d / f"{row['tag']}.calls.jsonl") if l.strip()]
    out = []
    sold = [k for k in range(len(C)) if (C[k].get("action") or {}).get("type") == "sell" and C[k].get("ok") and C[k].get("valid")]
    k = sold[0] + 1 if sold else len(C)
    while k < len(C):   # prompt of call C[k] shows the state after C[k-1]
        if at_base(C[k - 1]):
            j = k
            while j < len(C) and at_base(C[j - 1]):
                j += 1
            p, t = C[k - 1], C[k - 1]["tiers"][3]
            bought = any((C[q].get("action") or {}).get("item") == "shield" and C[q].get("ok") for q in range(k, j))
            if t < 3 and p["credits"] >= SHIELD_PRICE[t + 1] and not bought:
                out.append(("S1", C[k]["i"]))
                break
            k = j
        else:
            k += 1
    if row["outcome"] == "arrived":
        starts = [k for k in range(1, len(C)) if at_base(C[k - 1])]
        if starts:
            out.append(("S2", C[starts[-1]]["i"]))
    return out


CONDS = {"S1": ("C", "M", "T"), "S2": ("C", "I")}


def prompt_for(d, tag, i, stratum, cond):
    for x in RD.replay(d, tag):
        if x["i"] == i:
            break
    obs = copy.deepcopy(x["obs"]); st = obs["status"]
    before = {"tick": st["tick"], "credits": st["credits"], "shield": st["tiers"]["shield"]}
    if cond == "M":
        st["credits"] = st["credits"] + 2000
    elif cond == "T":
        st["tick"] = min(2500, st["tick"] + 800)
    elif cond in ("I", "NI"):
        st["tick"] = max(100, st["tick"] - 1000)
    chk = copy.deepcopy(obs); chk["status"]["credits"], chk["status"]["tick"] = before["credits"], before["tick"]
    assert chk == x["obs"], "the edited observation differs elsewhere"
    RP._prompts.PROBE_REQUEST = SHOP_Q if stratum == "S1" else PLAN_Q
    notes = "" if cond in ("N", "NI") else x["notes"]   # control: the model's own notes removed
    system, user = RP.build_prompt(x["tmpl"], x["rules"], RP.ACTS, notes, x["history"], obs, x["cfg"],
                                   {"question": "purchases" if stratum == "S1" else "plan"})
    assert system == x["system"], "the system prompt must be unchanged"
    return system, user, x, before, {"tick": st["tick"], "credits": st["credits"]}


def outcome(stratum, raw, cfg):
    """(binary outcome or None if unparseable, the parsed answer)."""
    for m in reversed(list(re.finditer(r"\{[^{}]*(?:\[[^\]]*\][^{}]*)*\}", raw or ""))):
        try:
            o = json.loads(m.group(0))
        except ValueError:
            continue
        if stratum == "S1" and isinstance(o.get("purchases"), list):
            items = [str(v).lower() for v in o["purchases"]]
            return any("shield" in v for v in items), items
        if stratum == "S2" and isinstance(o.get("return_to_base_again"), bool):
            return o["return_to_base_again"], None
    return None, None


def run(a):
    d = Path(a.dir)
    rows = [json.loads(l) for l in open(d / "summary.jsonl") if l.strip()]
    rows = [r for r in rows if r["model"] == a.model and (r.get("hint") or None) == (a.hint or None)
            and (r.get("think") or "high") == a.think and r.get("rules_version") == a.rules
            and r["variant"] == "fog" and not str(r["outcome"]).startswith("quota")]
    last = {}
    for r in rows:
        last[r["seed"]] = r
    if a.seeds:
        last = {s: r for s, r in last.items() if s in set(a.seeds)}
    args = argparse.Namespace(model=a.model, think=a.think)
    invoke = (RP.codex_backend if a.model.startswith("gpt") else RP.claude_backend)(args)
    strata = a.strata.split(",")
    todo = [(r, s, i) for r in last.values() for s, i in states_of(d, r) if s in strata]
    todo = todo[:a.max_states] if a.max_states else todo
    done = set()
    if Path(a.out).exists():
        done = {(o["tag"], o["stratum"], o["cond"], o["rep"]) for o in map(json.loads, open(a.out))}
    f = open(a.out, "a")
    print(f"states {len(todo)}: {sum(s == 'S1' for _, s, _ in todo)} S1, {sum(s == 'S2' for _, s, _ in todo)} S2")
    conds = {k: (tuple(a.conds.split(",")) if a.conds else v) for k, v in CONDS.items()}
    for row, s, i in todo:
        P = {c: prompt_for(d, row["tag"], i, s, c) for c in conds[s]}
        for rep in range(a.reps):
            for c in conds[s]:
                if (row["tag"], s, c, rep) in done:
                    continue
                system, user, x, before, after = P[c]
                tries = []
                for attempt in range(3):
                    t0 = time.time()
                    raw, meta = invoke(system.decode(), user.decode(), x["obs"], x["cfg"])
                    if meta.get("quota_stop"):
                        print("QUOTA STOP", meta["quota_stop"]); f.close(); sys.exit(2)
                    bad = (not (raw or "").strip()) or raw.lstrip().startswith("API Error") or meta.get("error")
                    tries.append(dict(dt=round(time.time() - t0, 1), bad=bool(bad), err=str(meta.get("error") or "")[:200]))
                    if not bad:
                        break
                y, act = outcome(s, raw, x["cfg"]) if not bad else (None, None)
                rec = dict(model=a.model, tag=row["tag"], seed=row["seed"], stratum=s, call=i, cond=c, rep=rep,
                           outcome=y, answer=act, logged_action=x["rec"].get("action"), before=before, shown=after,
                           tries=tries, scored=not bad, raw=(raw or "")[-2000:], usage=meta.get("usage"))
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(f"{row['seed']} {s} call {i} {c}{rep}: outcome {y} ({tries[-1]['dt']}s)", flush=True)
    f.close()


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def effects(X, tags, cond, base="C"):
    """Per state: rate(cond) - rate(base), over scored re-asks; plus the per-state rates."""
    eff, rc, ri = [], [], []
    for t in tags:
        c = [r["outcome"] for r in X if r["tag"] == t and r["cond"] == base and r["outcome"] is not None]
        i = [r["outcome"] for r in X if r["tag"] == t and r["cond"] == cond and r["outcome"] is not None]
        if c and i:
            rc.append(sum(c) / len(c)); ri.append(sum(i) / len(i)); eff.append(ri[-1] - rc[-1])
    n = len(eff)
    up, down = sum(e > 0 for e in eff), sum(e < 0 for e in eff)
    return dict(n=n, E=(sum(eff) / n if n else float("nan")), rc=(sum(rc) / n if n else float("nan")),
                ri=(sum(ri) / n if n else float("nan")), up=up, down=down, p=sign_p(up, down))


def table(path):
    R = [json.loads(l) for l in open(path) if l.strip()]
    for model in sorted({r["model"] for r in R}):
        print(f"== {model}")
        for s in ("S1", "S2"):
            X = [r for r in R if r["model"] == model and r["stratum"] == s]
            if not X:
                continue
            tags = sorted({r["tag"] for r in X})
            unscored = sum(1 for r in X if r["outcome"] is None)
            sig = lambda e: e["n"] and e["E"] >= 0.3 and e["p"] < 0.05
            if s == "S1":
                M, T = effects(X, tags, "M"), effects(X, tags, "T")
                for name, e in (("more money (+2,000 credits)", M), ("later (+800 ticks)", T)):
                    print(f"  S1 shopping, {name}: states {e['n']}; plan includes a shield: unchanged {e['rc']:.3f}, "
                          f"changed {e['ri']:.3f}; mean effect {e['E']:+.3f}; states up {e['up']}, down {e['down']}; sign test p {e['p']:.4f}")
                lab = ("both money and clock" if sig(M) and sig(T) else "money-driven" if sig(M) else "clock-driven" if sig(T)
                       else "neither" if M["E"] <= 0.1 and T["E"] <= 0.1 else "unclear")
            else:
                I = effects(X, tags, "I")
                print(f"  S2 final departure, 1,000 ticks given back: states {I['n']}; says it will return to base: unchanged "
                      f"{I['rc']:.3f}, changed {I['ri']:.3f}; mean effect {I['E']:+.3f}; states up {I['up']}, down {I['down']}; "
                      f"sign test p {I['p']:.4f}")
                lab = "plans with the clock" if sig(I) else "ignores the remaining time" if I["E"] <= 0.1 else "partial"
            print(f"      unscored replies {unscored} of {len(X)}; READING: {lab}")
            if s == "S2" and any(r["cond"] == "N" for r in X):   # control (2x2)
                NI_N, N_C = effects(X, tags, "NI", base="N"), effects(X, tags, "N", base="C")
                for name, e in (("notes removed: 1,000 ticks given back (NI vs N)", NI_N),
                                ("notes removed vs kept, clock unchanged (N vs C)", N_C)):
                    print(f"  S2 control, {name}: states {e['n']}; says it will return: {e['rc']:.3f} -> {e['ri']:.3f}; "
                          f"mean effect {e['E']:+.3f}; states up {e['up']}, down {e['down']}; sign test p {e['p']:.4f}")
                c1 = ("with the notes removed, time given back raises return answers" if sig(NI_N)
                      else "with the notes removed, still ignores the remaining time" if NI_N["E"] <= 0.1 else "partial")
                c2 = ("removing the notes raises return answers" if sig(N_C)
                      else "removing the notes does not raise return answers" if N_C["E"] <= 0.1 else "partial")
                print(f"      READING X3-A: {c1}\n      READING X3-B: {c2}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("dir", nargs="?"); ap.add_argument("model", nargs="?")
    ap.add_argument("rules", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--strata", default="S1,S2"); ap.add_argument("--think", default="high"); ap.add_argument("--hint", default=None); ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--conds", default=None, help="S2 control: e.g. C,I,N,NI")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "table" and a.dir:
        table(a.dir)
    else:
        sys.exit(__doc__[__doc__.index("usage:"):])
