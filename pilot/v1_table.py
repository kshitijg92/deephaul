"""Readings for the v1 reruns.

usage: v1_table.py PILOTDIR [--test]
  v1 arms (PILOTDIR/R1v03, effort high, fog, no hint):
    c_cap  = Codex gpt-6.2-astra, rules dh-0.3        c_loop = Codex, rules dh-0.3-loop
    o_cap  = Opus 5.5, rules dh-0.3                   f_cap  = Fable 5.2, rules dh-0.3
  v0 references on the same 16 R1 seeds (dh-0.2.1): R1step Codex / Opus / Fable high, and the Fable reason arm
  (R1reason, 7 seeds).
  --test maps the v1 arms onto finished data to check the arithmetic: c_cap -> v0 Codex, c_loop -> Codex with the
  intent note (R1intent), o_cap -> v0 Opus, f_cap -> v0 Fable. Its labels mean nothing. Cross-checks:
  L_loop = +8,997 (Codex intent vs Opus), H = -6,332 (Codex intent vs Codex v0).
An arm prints only once all 16 seeds have a finished row; a reading prints only once every arm it needs has.
Rows with a quota stop are ignored. A 10-invalid ending with 5 or more empty or "API Error: ..." replies (the CLI's own
error text) is a backend failure: flagged
RERUN and left out.
"""
import json, sys
from collections import Counter
from pathlib import Path

SEEDS = [355464386698371550, 6586889754634354150, 6512461735687360041, 7225987709779652640, 5255933266679340292,
         7232494565963692625, 4778693756383159972, 4907329340975224702, 1446832003221204222, 544141320441137557,
         5327315710784119553, 5365399989099378302, 3341847396061438903, 9052160405723337084, 5584400935043824303,
         4888384186593170927]
CODEX, OPUS, FABLE = "gpt-6.2-astra", "claude-opus-5-5", "claude-fable-5-2"
SUFFIX = "; the whole reply was ignored"
ARMS = {  # name: (subdir, model, hint, rules_version)
    "c_cap": ("R1v03", CODEX, None, "dh-0.3"),
    "c_loop": ("R1v03", CODEX, None, "dh-0.3-loop"),
    "o_cap": ("R1v03", OPUS, None, "dh-0.3"),
    "f_cap": ("R1v03", FABLE, None, "dh-0.3"),
    "codex_v0": ("R1step", CODEX, None, None),
    "opus_v0": ("R1step", OPUS, None, None),
    "fable_v0": ("R1step", FABLE, None, None),
    "fable_reason_v0": ("R1reason", FABLE, None, None),
}
TEST = {"c_cap": "codex_v0", "c_loop": ("R1intent", CODEX, "intent1", None), "o_cap": "opus_v0", "f_cap": "fable_v0"}
V1 = ("c_cap", "c_loop", "o_cap", "f_cap")


def episode(d, row):
    calls = [json.loads(l) for l in open(d / f"{row['tag']}.calls.jsonl") if l.strip()]
    ok = [r for r in calls if r.get("valid") and r.get("ok")]
    is_recall = lambda r, t: (r.get("action") or {}).get("type") == t and (r.get("action") or {}).get("item") == "recall"
    reasons = Counter((r.get("reason") or r.get("error") or "?").replace(SUFFIX, "") for r in calls if not r.get("valid"))
    return dict(outcome=row["outcome"], haul=row["haul"], calls=row["calls"], invalid=row["invalid"],
                ruse=sum(1 for r in ok if is_recall(r, "use")),
                rbuy=sum((r["action"].get("qty") or 1) for r in ok if is_recall(r, "buy")),
                refused_recall=sum(1 for r in calls if r.get("valid") and not r.get("ok") and is_recall(r, "use")),
                limit_err=sum(1 for r in calls if "recall_limit" in str(r.get("error") or "")),
                reasons=reasons, empty=sum(1 for r in calls if not (r.get("raw") or "").strip() or (r.get("raw") or "").lstrip().startswith("API Error")),
                sys_bytes=calls[0].get("sys_bytes") if calls else None,
                fp=(row.get("rules_sha"), row.get("tmpl_sha"), row.get("sys_sha")))


def load(base, test):
    res, rerun = {}, []
    for name, spec in ARMS.items():
        if test and name in TEST:
            t = TEST[name]
            spec = ARMS[t] if isinstance(t, str) else t
        sub, model, hint, rv = spec
        d = base / sub
        if not (d / "summary.jsonl").exists():
            continue
        for line in open(d / "summary.jsonl"):
            if not line.strip():
                continue
            r = json.loads(line)
            if (r["model"], r["think"], r.get("hint"), r.get("rules_version")) != (model, "high", hint, rv):
                continue
            if r["seed"] not in SEEDS or r.get("variant") != "fog":
                continue
            if str(r["outcome"]).startswith("quota_stop") or r.get("quota_stop"):
                continue
            e = episode(d, r)
            if e["outcome"] == "invalid_streak" and e["empty"] >= 5:
                rerun.append((name, r["seed"]))
                continue
            res[(name, r["seed"])] = e   # the last finished row per seed wins
    return res, rerun


def have(res, arm):
    return [s for s in SEEDS if (arm, s) in res]


def full(res, arm):
    return len(have(res, arm)) == 16


def paired(res, a, b):
    P = [s for s in SEEDS if (a, s) in res and (b, s) in res]
    d = [res[(a, s)]["haul"] - res[(b, s)]["haul"] for s in P]
    return dict(n=len(P), wins=sum(x > 0 for x in d), ties=sum(x == 0 for x in d), losses=sum(x < 0 for x in d),
                mean=(sum(d) / len(d) if d else 0.0))


def fmt(p):
    return f"n={p['n']:2} wins={p['wins']:2} ties={p['ties']} losses={p['losses']:2} mean_diff={p['mean']:>+9,.0f}"


def arm_block(res, arm):
    H = have(res, arm)
    print(f"\n== {arm}: {len(H)} of 16 seeds")
    if len(H) < 16:
        print("   fewer than 16 seeds: nothing shown")
        return
    E = [res[(arm, s)] for s in H]
    print(f"   fingerprints (rules_sha, tmpl_sha, sys_sha): {sorted({e['fp'] for e in E}, key=str)}; "
          f"first system prompt bytes {sorted({e['sys_bytes'] for e in E}, key=str)}")
    print(f"{'seed':>9} {'outcome':12} {'haul':>7} {'ruse':>4} {'rbuy':>4} {'refused':>7} {'invalid':>7}")
    for s in H:
        e = res[(arm, s)]
        print(f"{str(s)[:7]:>9} {e['outcome'][:12]:12} {e['haul']:>7,} {e['ruse']:>4} {e['rbuy']:>4} "
              f"{e['refused_recall']:>7} {e['invalid']:>7}")
    print(f"   arrived {sum(e['outcome'] == 'arrived' for e in E)} of 16; mean haul {sum(e['haul'] for e in E) / 16:,.0f}; "
          f"recalls used {sum(e['ruse'] for e in E)}; games using exactly 1: {sum(e['ruse'] == 1 for e in E)}; "
          f"games using 2+: {sum(e['ruse'] >= 2 for e in E)}; refused recall uses {sum(e['refused_recall'] for e in E)} "
          f"(recall_limit errors {sum(e['limit_err'] for e in E)})")
    rs = sum((e["reasons"] for e in E), Counter())
    print(f"   rejections by named reason: {dict(rs.most_common()) or 'none'}")


def main():
    base, test = Path(sys.argv[1]), "--test" in sys.argv
    res, rerun = load(base, test)
    if test:
        print("TEST MODE: v1 arms mapped onto finished v0/intent data; labels mean nothing")
    for name, s in rerun:
        print(f"RERUN: {name} seed {s} ended on the 10-invalid rule with 5+ empty or 'API Error' replies (backend failure)")
    for arm in V1:
        arm_block(res, arm)

    print("\n== Reading 1: Codex's lead under the cap (C-cap vs O-cap, paired)")
    if all(full(res, a) for a in ("c_cap", "c_loop", "o_cap")):
        p1, pl = paired(res, "c_cap", "o_cap"), paired(res, "c_loop", "o_cap")
        L_cap, W, L_loop = p1["mean"], p1["wins"], pl["mean"]
        if L_loop <= 0:
            lab = "not labelled (L_loop <= 0)"
        elif W >= 12 and L_cap >= 0.5 * L_loop:
            lab = "lead survives the cap"
        elif W <= 8 or L_cap <= 0.25 * L_loop:
            lab = "lead collapses"
        else:
            lab = "mixed"
        print(f"   C-cap vs O-cap:  {fmt(p1)}")
        print(f"   C-loop vs O-cap: {fmt(pl)}")
        print(f"   L_cap = {L_cap:+,.0f}; W = {W}; L_loop = {L_loop:+,.0f}; "
              f"0.5 L_loop = {0.5 * L_loop:+,.0f}; 0.25 L_loop = {0.25 * L_loop:+,.0f}")
        if L_loop > 0:
            print(f"   L_cap / L_loop = {L_cap / L_loop:.3f}")
        print(f"   READING 1: {lab}")
        if full(res, "f_cap"):
            print(f"   unlabelled, C-cap vs F-cap:  {fmt(paired(res, 'c_cap', 'f_cap'))}")
            print(f"   unlabelled, C-loop vs F-cap: {fmt(paired(res, 'c_loop', 'f_cap'))}")
        else:
            print("   C-cap vs F-cap: waits for F-cap's 16 seeds")
    else:
        print("   needs C-cap, C-loop and O-cap at 16 seeds")

    print("\n== Reading 2: the loop's price to Codex (C-loop vs C-cap, paired)")
    if all(full(res, a) for a in ("c_cap", "c_loop", "codex_v0")):
        p2, ph = paired(res, "c_loop", "c_cap"), paired(res, "c_loop", "codex_v0")
        P, K, H = p2["mean"], p2["wins"], ph["mean"]
        if K >= 11 and P > abs(H):
            lab = "the loop pays"
        elif K <= 8 or P <= abs(H):
            lab = "no price shown"
        else:
            lab = "unclear"
        print(f"   C-loop vs C-cap:    {fmt(p2)}")
        print(f"   C-loop vs Codex v0: {fmt(ph)}   (harness-plus-noise bound)")
        print(f"   P = {P:+,.0f}; K = {K}; H = {H:+,.0f}; |H| = {abs(H):,.0f}")
        if full(res, "o_cap"):
            L_loop = paired(res, "c_loop", "o_cap")["mean"]
            print(f"   P / L_loop = {P / L_loop:.3f}" if L_loop else "   P / L_loop: L_loop is 0")
        for a in ("c_cap", "c_loop"):
            E = [res[(a, s)] for s in SEEDS]
            print(f"   {a}: recalls used {sum(e['ruse'] for e in E)}; games using exactly 1: "
                  f"{sum(e['ruse'] == 1 for e in E)}; games using 2+: {sum(e['ruse'] >= 2 for e in E)}")
        print(f"   READING 2: {lab}")
    else:
        print("   needs C-cap and C-loop at 16 seeds")

    print("\n== Reading 3: descriptive")
    for arm, ref in (("o_cap", "opus_v0"), ("f_cap", "fable_v0")):
        if not full(res, arm):
            print(f"   {arm}: waits for its 16 seeds")
            continue
        R = [res[(ref, s)] for s in have(res, ref)]
        print(f"   {arm} vs {ref}: {fmt(paired(res, arm, ref))}; {ref} arrived "
              f"{sum(e['outcome'] == 'arrived' for e in R)} of {len(R)}, mean {sum(e['haul'] for e in R) / max(len(R), 1):,.0f}")
    if full(res, "f_cap"):
        print(f"   f_cap vs fable_reason_v0 (its seeds): {fmt(paired(res, 'f_cap', 'fable_reason_v0'))}")
    print("   v0 references: Codex high 15/16, mean 16,747; Opus high 15/16, 1,418; Fable high 4/16, 1,297")


if __name__ == "__main__":
    main()
