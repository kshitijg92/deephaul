"""Two-game readout per seed.

usage: two_game_table.py PILOTDIR LABEL=G1SUB:G2SUB[+G2SUB...]:BACKEND:MODEL:THINK[:HINT] [...] [--sign A,B ...]
  Game 1 is the arm_table row in G1SUB; game 2 is the first matching row in the G2SUB list (for example the Codex high
  arm's second games live in R1v03_rep2 and, for seeds 0-3, in the parity repeats R1cli_repeat).
  Per arm: game 1, game 2 and the two-game mean of Haul/UB_market (mean +- SE over seeds with both games); M_run (mean
  |game 2 - game 1| of Haul/UB_market); arrivals per game; seeds whose arrival outcome differs.
  --sign A,B: two-sided sign test on each seed's two-game mean Haul (seeds where both arms have two games; ties dropped).
  Backend failures and quota stops are left out as in arm_table.py."""
import sys
from pathlib import Path

import arm_table as A  # A.game uses A.UB, including ub_r2.json.


def arm(d, g1, g2s, backend, model, think, hint=None):
    G1 = {r["seed"]: A.game(d, g1, r) for r in A.rows(d, g1, backend, model, think, hint).values()}
    G2 = {}
    for sub in g2s:
        for s, r in A.rows(d, sub, backend, model, think, hint).items():
            G2.setdefault(s, A.game(d, sub, r))
    ok = lambda g: g is not None and not g["backend_failure"]
    seeds = [s for s in G1 if ok(G1[s]) and ok(G2.get(s))]
    return {s: (G1[s], G2[s]) for s in seeds}, len(G1), len(G2)


def main():
    d = Path(sys.argv[1]); specs, pairs = [], []
    args = sys.argv[2:]
    while args:
        a = args.pop(0)
        if a == "--sign":
            pairs.append(args.pop(0).split(","))
        else:
            lab, spec = a.split("=", 1)
            f = spec.split(":")
            specs.append((lab, f[0], f[1].split("+"), f[2], f[3], f[4], f[5] if len(f) > 5 else None))
    R = {}
    w = max(len(s[0]) for s in specs) + 1
    print(f"{'arm':{w}s} {'seeds':>5s} {'game 1':>15s} {'game 2':>15s} {'two-game mean':>15s} {'M_run':>6s} "
          f"{'arrived g1/g2':>13s} {'arrival differs':>15s} {'min/game':>8s}")
    for lab, g1, g2s, backend, model, think, hint in specs:
        P, n1, n2 = arm(d, g1, g2s, backend, model, think, hint)
        R[lab] = (P, model)
        if not P:
            print(f"{lab:{w}s}     0 (game 1 rows {n1}, game 2 rows {n2})"); continue
        a = [p[0]["norm"] for p in P.values()]; b = [p[1]["norm"] for p in P.values()]
        m = [(x + y) / 2 for x, y in zip(a, b)]
        (ma, sa), (mb, sb), (mm, sm) = A.ms(a), A.ms(b), A.ms(m)
        mrun = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
        arr = lambda i: sum(p[i]["outcome"] == "arrived" for p in P.values())
        diff = sum((p[0]["outcome"] == "arrived") != (p[1]["outcome"] == "arrived") for p in P.values())
        mins = sum(p[0]["wall"] + p[1]["wall"] for p in P.values()) / 2 / len(P) / 60
        print(f"{lab:{w}s} {len(P):5d} {ma:6.3f} ± {sa:5.3f} {mb:6.3f} ± {sb:5.3f} {mm:6.3f} ± {sm:5.3f} {mrun:6.3f} "
              f"{arr(0):>6d}/{arr(1):<6d} {diff:15d} {mins:8.1f}")
        if len(P) < max(n1, n2):
            print(f"   {lab}: incomplete, {len(P)} seeds with two games (game 1 rows {n1}, game 2 rows {n2})")
    print("Haul/UB_market; mean +- SE over seeds with two games. M_run = mean |game 2 - game 1|.")
    for x, y in pairs:
        PX, PY = R[x][0], R[y][0]
        common = sorted(set(PX) & set(PY))
        hx = {s: (PX[s][0]["haul"] + PX[s][1]["haul"]) / 2 for s in common}
        hy = {s: (PY[s][0]["haul"] + PY[s][1]["haul"]) / 2 for s in common}
        wa = sum(hx[s] > hy[s] for s in common); wb = sum(hy[s] > hx[s] for s in common); n = wa + wb
        p = min(1.0, 2 * sum(A.comb(n, k) for k in range(0, min(wa, wb) + 1)) / 2 ** n) if n else 1.0
        print(f"SIGN TEST on two-game mean Haul, {x} vs {y}: {len(common)} seeds; {x} wins {wa}, {y} wins {wb}, "
              f"ties {len(common) - n}; two-sided p = {p:.4f}")


if __name__ == "__main__":
    main()
