"""Spec v0.2 arithmetic for SPEC 3.7 / 6.4 / 9.2: CPU-hours and LLM-call counts from the declared job graph.
Run:  .venv/bin/python -B cpu_plan.py
"""
h = lambda minutes: minutes / 60.0
rows = [
 # (phase, item, cpu-hours)
 ("dev", "tiny suite: exact solver cap 80 min + 2 planners x 40 fixtures x 30 s", h(80) + h(2 * 40 * 0.5)),
 ("dev", "dev 0-31 cold P_A + P_B Haul, 10 min each", h(32 * 2 * 10)),
 ("dev", "dev 32-63 feasibility witnesses, 1 min per planner", h(32 * 2 * 1)),
 ("dev", "dev 64-127 cold P_A + P_B Haul, 10 min each (A7, script selection, FRP check a)", h(64 * 2 * 10)),
 ("dev", "dev 64-127 polish, 5 min", h(64 * 5)),
 ("dev", "acceptance planner variants on dev 0-31: A1 + A4 (P_A) + A3 Sprint P_A + Sprint P_B, 10 min each", h(32 * 4 * 10)),
 ("dev", "dev convergence pre-check, dev 0-23, resume to 4x (30 more min per planner)", h(24 * 2 * 30)),
 ("heldout", "K1 cold P_A + P_B Haul, 10 min each", h(96 * 2 * 10)),
 ("heldout", "K1 polish, 5 min", h(96 * 5)),
 ("heldout", "Sprint references H000-H015, 2 planners x 10 min", h(16 * 2 * 10)),
 ("heldout", "held-out convergence H000-H023, resume to 4x", h(24 * 2 * 30)),
]
tot = {}
for ph, name, v in rows:
    tot[ph] = tot.get(ph, 0) + v
    print(f"{ph:8s} {v:7.2f}  {name}")
print({k: round(v, 2) for k, v in tot.items()}, "total", round(sum(tot.values()), 2))
print("conditional: K1x planners 96 x (2x10 + 5) min =", round(h(96 * 25), 2), "; one violation rescue 2 x 40 min =", round(h(80), 2),
      "; optional LP bound K1 at 60 s =", round(96 * 60 / 3600, 2))
print("budget escalation (cold Haul budgets double): K1 cold 32 -> 64 -> 128 h; convergence 24 -> 48 -> 96 h")
print("FRP: K1 2 variants at 65 s mean =", round(96 * 2 * 65 / 3600, 2), "h; ceiling 600 s =", 96 * 2 * 600 / 3600, "h")
frp_dev = {"ladder 3 rungs x 64 seeds x 2 variants": 3 * 64 * 2, "ordinary 64-127": 128, "singleton truth 64-127": 128,
           "cadence tuning 6 cadences x dev 0-63": 6 * 64 * 2, "cadence check 64-127": 128}
print("FRP dev episodes:", frp_dev, "total", sum(frp_dev.values()), "=", round(sum(frp_dev.values()) * 65 / 3600, 2), "h at 65 s")
grid = 384 * 64 * 2
print("expert grid episodes:", grid, "->", round(grid / 3600, 2), "h at 1 s,", round(grid * 10 / 3600, 2), "h at 10 s")
# stage A episode counts on K1 (output trajectories)
k1 = 96
stageA = {"random 8 rollouts x 2 variants": k1 * 8 * 2, "dive": k1 * 2, "greedy": k1 * 2, "expert": k1 * 2, "FRP": k1 * 2,
          "4 controllers": k1 * 2 * 4, "oracle (i) and (ii)": k1 * 2 * 2}
print("stage A policy episodes on K1:", stageA, "total", sum(stageA.values()))
print("planner trajectories: Haul cold", k1 * 2, "+ polish", k1, "+ Sprint cold", 16 * 2, "=", k1 * 3 + 32, "; convergence", 24 * 2)
x = {"script x2 variants": 96 * 2, "FRP": 96 * 2, "random": 96 * 16, "oracle": 96 * 4}
print("K1x extension policy episodes:", x, "total", sum(x.values()), "; planner trajectories", 96 * 3)
# LLM calls (sol_rule_oc2 rule, SPEC 9.3): 2 models x K2 = H000-H025 (26 fog seeds), one endpoint, no K2x
eps = 2 * 26
print("LLM stage B:", eps, "episodes -> expected", eps * 230, "calls at 230/episode;", eps * 230 + 108,
      "with the shared reserve; hard maximum", eps * (400 + 21) + 108)
print("LLM S4 dev-seed diagnostic (optional, post-verdict, outside the stage-B budget): 8 episodes -> at most", 8 * 421)
print("dev A7 episodes (64 seeds x 2 variants): FRP, expert, expert-(ii), 4 controllers =", 64 * 2 * 7)
