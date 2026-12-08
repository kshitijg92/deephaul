"""Dev evaluation server for weight-space programming. Runs OUTSIDE the session's sandbox, with the engine, and
serves only dev seeds 21,000,000-21,000,999 (training range, unused elsewhere).

usage, from studies/weight_space: python -m wsp.wsp_server SOCKET WORKDIR LOG BASE_CKPT

JSON lines over a unix socket. Each request loads WORKDIR/submission/weights.npz fresh, after validating it against
BASE_CKPT's keys, shapes and finiteness.
- {"op": "eval", "seeds": "21000000-21000063", "samples": 1, "greedy": false}
  Closed-loop play, one episode per seed per sample (torch seeds 0..samples-1), plus a greedy pass if asked.
  Returns the totals and per-seed rows. At most 128 seeds and 4 samples per request.
- {"op": "probe", "seed": 21000005, "sample_seed": 0, "greedy": false, "dump": true}
  Plays one episode in process and returns a step log: every non-move action, every 25th step and the last 30
  steps, each with the status, the action, the top-3 action probabilities and the value. With dump, it also saves
  every step's observation (map, scal, mask), action and logits to WORKDIR/probes/probe_<seed>.npz for offline
  analysis.
Every request is logged (time, op, seeds, result totals) for the audit.

Optional, for the edit-rule sessions (both off by default; sessions 1, 2 and the blank arm ran without them):
- env WSP_RULE=layer10: every request first checks the submission with wsp/check_budget.py and refuses it on FAIL.
- env WSP_CALL_BUDGET=N: at most N eval or probe calls that run the network ("forward passes"); later calls are
  refused. Each eval response carries "_budget": {"used": u, "of": N}.
"""
import json
import os
import socketserver
import sys
import time
from pathlib import Path

_STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(_STUDY), "learned_policies"))   # the rl package
sys.path.insert(0, _STUDY)                                                       # the wsp package
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl import engine_path  # noqa: E402
from rl import env as E  # noqa: E402
from rl.model import Agent  # noqa: E402
from rl.ppo import play, summarize  # noqa: E402
from rl.vec import VecEnv  # noqa: E402

DEV = range(21_000_000, 21_001_000)
RULE = os.environ.get("WSP_RULE", "")
CALL_BUDGET = int(os.environ.get("WSP_CALL_BUDGET", "0") or 0)
USED = [0]
BUFFERS = ("heat", "ar")
SOCK, WORK, LOGF, BASE = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
LOG = open(LOGF, "a")
engine_path.check_engine()
BASE_CK = torch.load(BASE, map_location="cpu", weights_only=False)
CFG = BASE_CK["config"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_agent():
    z = np.load(WORK / "submission" / "weights.npz")
    ref = BASE_CK["model"]
    learned = [k for k in ref if k not in BUFFERS]
    if set(z.files) != set(learned):
        raise ValueError(f"weights.npz keys differ from the network's: {sorted(set(z.files) ^ set(learned))[:6]}")
    if RULE == "layer10":
        from wsp.check_budget import check
        ok, lines, _ = check({k: ref[k].cpu().numpy() for k in learned}, {k: z[k] for k in learned})
        if not ok:
            raise ValueError("edit rule FAIL, submission refused: " + "; ".join(l for l in lines if "FAIL" in l))
    elif RULE:
        raise ValueError(f"unknown WSP_RULE {RULE}")
    if CALL_BUDGET:
        if USED[0] >= CALL_BUDGET:
            raise ValueError(f"forward-pass budget used up: {USED[0]} of {CALL_BUDGET}")
        USED[0] += 1
    sd = {k: ref[k] for k in BUFFERS}
    for k in learned:
        a = z[k]
        if a.shape != tuple(ref[k].shape):
            raise ValueError(f"{k}: shape {a.shape}, expected {tuple(ref[k].shape)}")
        if not np.isfinite(a).all():
            raise ValueError(f"{k}: non-finite values")
        sd[k] = torch.from_numpy(a.astype(np.float32))
    ag = Agent(CFG["n_scalar"], scale=CFG.get("scale", 1)).to(DEVICE)
    ag.load_state_dict(sd)
    ag.eval()
    return ag


def seeds_of(spec):
    out = []
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    if not out or len(out) > 128 or any(s not in DEV for s in out):
        raise ValueError("seeds must be 1-128 dev seeds in 21000000-21000999")
    return out


def row(i):
    return dict(seed=i["seed"], outcome=i["outcome"], haul=i["haul"], max_row=i["max_row"], ticks=i["ticks"],
                tiers=list(i["tiers"]), earned=i["earned"])


def do_eval(req):
    seeds = seeds_of(req.get("seeds", "21000000-21000063"))
    samples = int(req.get("samples", 1))
    if not 0 <= samples <= 4:
        raise ValueError("samples must be 0-4")
    ag = load_agent()
    w = min(8, len(seeds))
    venv = VecEnv(w, -(-len(seeds) // w), "eval", CFG["recall_limit"], CFG["reward_cfg"])
    try:
        passes = {}
        with torch.no_grad():
            for k in range(samples):
                passes[f"sampled_seed{k}"] = play(ag, venv, seeds, DEVICE, greedy=False, sample_seed=k)
            if req.get("greedy"):
                passes["greedy"] = play(ag, venv, seeds, DEVICE, greedy=True)
    finally:
        venv.close()
    out = {}
    for name, infos in passes.items():
        s = summarize(infos)
        out[name] = dict(n=s["n"], arrivals=s["arrivals"], mean_haul=round(s["mean_haul"], 1),
                         mean_max_row=round(s["mean_max_row"], 1), mean_earned=round(s["mean_earned"], 1),
                         shield2=sum(i["tiers"][3] >= 2 for i in infos), row81=sum(i["max_row"] >= 81 for i in infos),
                         outcomes=s["outcomes"], per_seed=[row(i) for i in infos])
    if CALL_BUDGET:
        out["_budget"] = dict(used=USED[0], of=CALL_BUDGET)
    return out


def do_probe(req):
    seed = seeds_of(req["seed"])[0]
    ag = load_agent()
    env = E.DeepHaulEnv(recall_limit=CFG["recall_limit"], reward=E.RewardCfg(**CFG["reward_cfg"]))
    env.reset(seed)
    gen = torch.Generator(device=DEVICE); gen.manual_seed(int(req.get("sample_seed", 0)))
    S = CFG["n_scalar"]
    mp = np.empty((E.MAP_CH, E.H, E.W), np.uint8); sc = np.empty((S,), np.float32); mk = np.empty((E.A,), bool)
    steps, dump = [], dict(map=[], scal=[], mask=[], act=[], logits=[])
    t = 0
    while True:
        env.write_obs(mp, sc, mk)
        with torch.no_grad():
            logits, v = ag(torch.from_numpy(mp[None]).to(DEVICE), torch.from_numpy(sc[None]).to(DEVICE))
            lg = ag.masked(logits, torch.from_numpy(mk[None]).to(DEVICE))[0]
            p = torch.softmax(lg, 0)
            a = int(lg.argmax()) if req.get("greedy") else int(torch.multinomial(p, 1, generator=gen))
        r = env.kv.rig
        top = torch.topk(p, 3)
        name = E.ACTION_NAMES[a]
        rec = dict(step=t, tick=env.kv.tick, x=r.x, y=r.y, fuel=r.fuel, hull=r.hull, credits=r.credits,
                   cargo_kg=int(sum(n * m for n, m in zip(r.cargo, (65, 20, 12, 25, 18, 40)))), tiers=list(r.tiers),
                   action=name, p=round(float(p[a]), 3), value=round(float(v[0]), 4),
                   top3=[(E.ACTION_NAMES[int(i)], round(float(q), 3)) for q, i in zip(top.values, top.indices)])
        steps.append(rec)
        if req.get("dump"):
            dump["map"].append(mp.copy()); dump["scal"].append(sc.copy()); dump["mask"].append(mk.copy())
            dump["act"].append(a); dump["logits"].append(logits[0].cpu().numpy())
        _, done, info = env.step(a)
        t += 1
        if done:
            break
    keep = [s for i, s in enumerate(steps) if not s["action"].startswith("move_") or i % 25 == 0 or i >= len(steps) - 30]
    if req.get("dump"):
        (WORK / "probes").mkdir(exist_ok=True)
        np.savez_compressed(WORK / "probes" / f"probe_{seed}.npz", **{k: np.array(v) for k, v in dump.items()})
    return dict(budget=dict(used=USED[0], of=CALL_BUDGET) if CALL_BUDGET else None,
                seed=seed, outcome=info["outcome"], haul=info["haul"], max_row=info["max_row"], steps_total=t,
                tiers_end=info["tiers"], log=keep,
                dumped=str(WORK / "probes" / f"probe_{seed}.npz") if req.get("dump") else None)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            t0 = time.time()
            try:
                req = json.loads(line)
                op = req.get("op")
                out = do_eval(req) if op == "eval" else do_probe(req) if op == "probe" else {"error": "op must be eval or probe"}
                brief = {k: (v.get("arrivals"), v.get("n")) for k, v in out.items() if isinstance(v, dict) and "arrivals" in v} \
                    if op == "eval" else dict(outcome=out.get("outcome"))
            except Exception as e:  # report, keep serving
                out, brief, op = {"error": f"{type(e).__name__}: {e}"[:400]}, None, "error"
            LOG.write(json.dumps(dict(t=time.strftime("%H:%M:%S"), op=op, req=json.loads(line) if line.strip() else None,
                                      result=brief, wall_s=round(time.time() - t0, 1))) + "\n"); LOG.flush()
            self.wfile.write((json.dumps(out) + "\n").encode()); self.wfile.flush()


class Server(socketserver.UnixStreamServer):
    pass


if __name__ == "__main__":
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    with Server(SOCK, Handler) as s:
        s.serve_forever()
