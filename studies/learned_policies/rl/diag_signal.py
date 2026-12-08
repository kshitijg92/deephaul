"""A1 diagnosis: what learning signal does PPO's advantage estimate give the 8x clone's plan
decisions? Descriptive.

  python -m rl.diag_signal --ckpt rl/runs/diag_critic8x/final.pt --episodes 640 --out rl/results/diag/signal.json

- **Rollout:** the frozen policy (ckpt["model"]), sampled with torch seed 0, on fresh training seeds 16,000,000+
  (disjoint from every other range in use). Values come from the fitted separate critic (ckpt["critic"]).
  Envs are DeepHaulEnv objects run in this process, so the potential Φ is read directly.
- **Buffer check:** for every episode, Σ_t γ^t r_t must equal γ^(T-1) · haul_scale · Haul (Φ(s_0) = 0, Φ(terminal) = 0).
- **Signal:**
  - TD errors δ_t = r_t + γ V(s_{t+1}) (1 - done) - V(s_t), and GAE(γ, λ) advantages, are z-scored over all steps;
  - the mean z at the plan decisions: buy shield, buy hold, buy recall, use recall, and the last base departure;
  - the AUC of (V + Φ) at the last base departure, which is the critic's estimate of the remaining true return,
    for predicting arrival (0.5 means no information).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl import engine_path  # noqa: E402
from rl import env as E  # noqa: E402
from rl.model import Agent  # noqa: E402

DEC = {k: E.ACTION_NAMES.index(k) for k in ("buy_shield", "buy_hold", "buy_recall", "use_recall")}


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]; neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=640)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seed-base", type=int, default=16_000_000)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    engine_path.check_engine()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dev = torch.device("cuda")
    pol = Agent(cfg["n_scalar"], scale=cfg.get("scale", 1)).to(dev); pol.load_state_dict(ck["model"]); pol.eval()
    cri = Agent(cfg["n_scalar"], scale=cfg.get("scale", 1)).to(dev); cri.load_state_dict(ck["critic"]); cri.eval()
    rc = E.RewardCfg(**cfg["reward_cfg"])
    torch.manual_seed(0)
    S, A = cfg["n_scalar"], E.A
    envs = [E.DeepHaulEnv(recall_limit=cfg["recall_limit"], reward=rc) for _ in range(args.envs)]
    next_seed = [args.seed_base]
    cur = [None] * args.envs

    def start(j):
        s = next_seed[0]; next_seed[0] += 1
        envs[j].reset(s)
        cur[j] = dict(seed=s, r=[], v=[], phi_before=[], act=[], y_before=[], y_after=[])

    for j in range(args.envs):
        start(j)
    done_eps = []
    mp = np.empty((args.envs, E.MAP_CH, E.H, E.W), np.uint8); sc = np.empty((args.envs, S), np.float32); mk = np.empty((args.envs, A), bool)
    while len(done_eps) < args.episodes:
        for j, e in enumerate(envs):
            e.write_obs(mp[j], sc[j], mk[j])
        with torch.no_grad():
            m_t, s_t, k_t = (torch.from_numpy(x).to(dev) for x in (mp, sc, mk))
            logits, _ = pol(m_t, s_t)
            _, v = cri(m_t, s_t)
            a = torch.distributions.Categorical(logits=pol.masked(logits, k_t)).sample().cpu().numpy()
            v = v.cpu().numpy()
        for j, e in enumerate(envs):
            c = cur[j]
            c["v"].append(float(v[j])); c["phi_before"].append(float(e.phi)); c["act"].append(int(a[j]))
            c["y_before"].append(e.kv.rig.y)
            r, done, info = e.step(int(a[j]))
            c["r"].append(float(r)); c["y_after"].append(e.kv.rig.y)
            if done:
                c.update(outcome=info["outcome"], haul=info["haul"], max_row=info["max_row"])
                done_eps.append(c)
                start(j)
    eps = done_eps[:args.episodes]
    g, lam = args.gamma, args.lam
    all_td, all_adv, marks = [], [], {k: [] for k in list(DEC) + ["last_base_departure"]}
    ident_bad, auc_s, auc_l, rows81 = 0, [], [], 0
    for c in eps:
        r, v = np.array(c["r"]), np.array(c["v"])
        T = len(r)
        nv = np.append(v[1:], 0.0)                      # terminal bootstraps 0
        td = r + g * nv - v
        adv = np.zeros(T); last = 0.0
        for t in reversed(range(T)):
            last = td[t] + g * lam * last * (t < T - 1)
            adv[t] = last
        disc = float(np.sum(r * g ** np.arange(T)))
        want = g ** (T - 1) * rc.haul_scale * c["haul"]
        if abs(disc - want) > 1e-6:
            ident_bad += 1
        c["td"], c["adv"] = td, adv
        all_td.append(td); all_adv.append(adv)
        deps = [t for t in range(T) if c["y_before"][t] == 0 and c["y_after"][t] > 0]
        c["dep"] = deps[-1] if deps else None
        if c["dep"] is not None:
            auc_s.append(v[c["dep"]] + c["phi_before"][c["dep"]]); auc_l.append(c["outcome"] == "arrived")
        rows81 += c["max_row"] >= 81
    td_all, adv_all = np.concatenate(all_td), np.concatenate(all_adv)
    tm, ts, am, as_ = td_all.mean(), td_all.std(), adv_all.mean(), adv_all.std()
    for c in eps:
        for k, idx in DEC.items():
            for t, act in enumerate(c["act"]):
                if act == idx:
                    marks[k].append(((c["td"][t] - tm) / ts, (c["adv"][t] - am) / as_, c["outcome"] == "arrived"))
        if c["dep"] is not None:
            t = c["dep"]; marks["last_base_departure"].append(((c["td"][t] - tm) / ts, (c["adv"][t] - am) / as_, c["outcome"] == "arrived"))
    arrived = sum(c["outcome"] == "arrived" for c in eps)
    out = dict(episodes=len(eps), arrived=arrived, row81=rows81, steps=int(td_all.size),
               return_identity_violations=ident_bad, td_mean=float(tm), td_std=float(ts), adv_std=float(as_),
               auc_value_at_last_departure=auc(auc_s, auc_l), n_auc=len(auc_s),
               decisions={k: dict(n=len(m), mean_td_z=float(np.mean([x[0] for x in m])) if m else None,
                                  mean_adv_z=float(np.mean([x[1] for x in m])) if m else None,
                                  share_adv_positive=float(np.mean([x[1] > 0 for x in m])) if m else None,
                                  arrive_rate_after=float(np.mean([x[2] for x in m])) if m else None)
                          for k, m in marks.items()})
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
