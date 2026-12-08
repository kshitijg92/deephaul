"""Single-file CleanRL-style PPO for DeepHaul (masked categorical policy, GAE).

  python -m rl.ppo --run-dir rl/runs/NAME --workers 14 --envs-per-worker 16

Writes <run-dir>/train.jsonl (one row per update, plus "val" rows), <run-dir>/config.json and
checkpoints <run-dir>/ckpt_*.pt, best.pt (validation rule below), final.pt.

Validation: sampled play (torch seed --val-sample-seed, one episode per seed) on --val-seeds
validation seeds 20_000_000+i, every --val-every-min minutes and at the end; greedy is logged as
secondary ("val_greedy"). best.pt = highest sampled (mean Haul, arrivals, mean deepest row),
compared lexicographically. R1 seeds are never used here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, deque
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from rl import engine_path  # noqa: E402
from rl import env as E  # noqa: E402
from rl.vec import VAL_BASE, VecEnv  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--envs-per-worker", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=256, help="rollout length per env")
    p.add_argument("--total-steps", type=int, default=0, help="env steps; 0 = until --wall-min")
    p.add_argument("--wall-min", type=float, default=0.0, help="stop after this many minutes (0 = no limit)")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--anneal-lr", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--minibatches", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.0)
    p.add_argument("--w-depth", type=float, default=1.0)
    p.add_argument("--w-earn", type=float, default=1e-4)
    p.add_argument("--haul-scale", type=float, default=1e-4)
    p.add_argument("--terminal-potential", choices=("zero", "keep"), default="zero",
                   help="zero = potential-based (default); keep = NOT policy-invariant (diagnostic only)")
    p.add_argument("--reward", choices=("potential", "econ"), default="potential",
                   help="econ = sales income + small depth potential + arrival bonus (NOT policy-invariant)")
    p.add_argument("--econ-kappa", type=float, default=1e-3)
    p.add_argument("--econ-w-depth", type=float, default=0.3)
    p.add_argument("--econ-arrival-bonus", type=float, default=2.0)
    p.add_argument("--val-sample-seed", type=int, default=0, help="torch seed of the sampled validation readout")
    p.add_argument("--recall-limit", type=int, default=1,
                   help="1 = at most one recall per game (default); -1 = no limit (dh-0.2.1)")
    p.add_argument("--pool-size", type=int, default=32)
    p.add_argument("--fresh-prob", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--val-seeds", type=int, default=64)
    p.add_argument("--val-every-min", type=float, default=15.0)
    p.add_argument("--val-sampled", type=int, default=1, help="also log a greedy pass (secondary; never used for best.pt)")
    p.add_argument("--val-workers", type=int, default=0, help="0 = same as --workers")
    p.add_argument("--ckpt-every-min", type=float, default=30.0)
    p.add_argument("--log-every", type=int, default=1)
    # Fine-tuning from a behaviour clone. All default off: plain PPO is unchanged.
    p.add_argument("--init-ckpt", default="", help="start from this checkpoint's model weights (not its optimizer)")
    p.add_argument("--critic-warmup-updates", type=int, default=0,
                   help="for the first N updates only the value head is trained (policy and trunk frozen)")
    p.add_argument("--kl-ckpt", default="", help="frozen reference policy; KL(ref || pi) is logged every update")
    p.add_argument("--kl-coef", type=float, default=0.0, help="weight of KL(ref || pi) in the loss (0 = log only)")
    p.add_argument("--val-at-start", type=int, default=0, help="1 = a validation pass at update 0 (also seeds best.pt)")
    p.add_argument("--separate-critic", type=int, default=0,
                   help="1 = the value comes from a second network (initialised like the policy, own optimiser); "
                        "during --critic-warmup-updates only it trains")
    p.add_argument("--val-samples", type=int, default=1,
                   help="sampled episodes per validation seed (torch seeds val_sample_seed+k); with K>1 best.pt is "
                        "chosen by (arrivals, row-81 crossings, mean Haul) over all K*seeds episodes")
    # BC-anchored PPO: a cross-entropy loss on a minibatch of the bot's states and actions is added to
    # the policy loss after the critic warm-up. Off (0) by default, so earlier runs are unchanged.
    p.add_argument("--bc-demos", default="", help="directory with map/scal/mask/act .npy (rl/dapg_demos.py)")
    p.add_argument("--bc-coef", type=float, default=0.0, help="weight of the BC cross-entropy (0 = off)")
    p.add_argument("--bc-batch", type=int, default=512, help="demonstration states per policy minibatch")
    p.add_argument("--bc-decay", choices=("none", "linear"), default="none",
                   help="linear: the weight falls linearly from --bc-coef after the warm-up to 0 at --total-steps")
    return p.parse_args(argv)


def to_dev(buf, dev):
    return (torch.from_numpy(buf["map"]).to(dev, non_blocking=True),
            torch.from_numpy(buf["scal"]).to(dev, non_blocking=True),
            torch.from_numpy(buf["mask"]).to(dev, non_blocking=True))


@torch.no_grad()
def play(agent, venv: VecEnv, seeds, dev, greedy=True, sample_seed=None):
    """Play each seed once (one slot per seed, batched). Returns per-seed info dicts in seed order.

    Sampled play draws from a torch.Generator seeded with `sample_seed`, with deterministic cuDNN,
    so a checkpoint's sampled readout on a fixed seed list is reproducible."""
    gen = None
    if not greedy:
        gen = torch.Generator(device=dev)
        gen.manual_seed(0 if sample_seed is None else int(sample_seed))
    bench, det = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    try:
        return _play(agent, venv, seeds, dev, greedy, gen)
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = bench, det


def _play(agent, venv, seeds, dev, greedy, gen):
    out = {}
    pending = list(seeds)
    while pending:
        batch, pending = pending[:venv.n], pending[venv.n:]
        venv.assign(batch)
        live = set(range(len(batch)))
        rec = getattr(agent, "recurrent", False)
        h = agent.init_hidden(venv.n, dev) if rec else None   # every slot starts its episode here (eval mode)
        while live:
            mp_, sc, mk = to_dev(venv.buf, dev)
            if rec:
                logits, _, h = agent.step(mp_, sc, h)
            else:
                logits, _ = agent(mp_, sc)
            logits = agent.masked(logits, mk)
            if greedy:
                a = logits.argmax(1)
            else:
                a = torch.multinomial(torch.softmax(logits, 1), 1, generator=gen).squeeze(1)
            venv.step_async(a.cpu().numpy())
            for slot, info in venv.step_wait():
                out[batch[slot]] = info
                live.discard(slot)
    return [out[s] for s in seeds]


def summarize(infos):
    n = max(len(infos), 1)
    arr = [i for i in infos if i["outcome"] == "arrived"]
    return dict(n=len(infos), arrivals=len(arr), arrival_rate=len(arr) / n,
                mean_haul=sum(i["haul"] for i in infos) / n,
                mean_max_row=sum(i["max_row"] for i in infos) / n,
                mean_ticks=sum(i["ticks"] for i in infos) / n,
                mean_earned=sum(i["earned"] for i in infos) / n,
                outcomes=dict(Counter(i["outcome"] for i in infos)),
                recalls=sum(i["recalls_used"] for i in infos))


def main(argv=None):
    args = parse(argv)
    os.makedirs(args.run_dir, exist_ok=True)
    core = engine_path.check_engine()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    reward = dict(gamma=args.gamma, w_depth=args.w_depth, w_earn=args.w_earn, haul_scale=args.haul_scale,
                  terminal_potential=args.terminal_potential, mode=args.reward, econ_kappa=args.econ_kappa,
                  econ_w_depth=args.econ_w_depth, econ_arrival_bonus=args.econ_arrival_bonus)
    recall_limit = None if args.recall_limit < 0 else args.recall_limit
    # Workers first (forkserver), then CUDA.
    venv = VecEnv(args.workers, args.envs_per_worker, "train", recall_limit, reward,
                  args.pool_size, args.fresh_prob, rng_seed=args.seed)
    vw = args.val_workers or args.workers
    val_seeds = [VAL_BASE + i for i in range(args.val_seeds)]
    vvenv = VecEnv(vw, -(-len(val_seeds) // vw), "eval", recall_limit, reward) if args.val_seeds else None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    N, T, S, A = venv.n, args.num_steps, venv.S, venv.A
    scale = 1
    if args.init_ckpt:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        assert ck0["config"]["n_scalar"] == S, "init checkpoint has a different observation"
        scale = ck0["config"].get("scale", 1)
    agent = Agent(S, scale=scale).to(dev)
    if args.init_ckpt:
        agent.load_state_dict(ck0["model"])
    ref = None
    if args.kl_ckpt:
        ckr = torch.load(args.kl_ckpt, map_location="cpu", weights_only=False)
        ref = Agent(S, scale=ckr["config"].get("scale", 1)).to(dev)
        ref.load_state_dict(ckr["model"])
        ref.eval()
        for q in ref.parameters():
            q.requires_grad_(False)
    v_params = {id(q) for q in agent.v.parameters()}
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    critic = opt_v = None
    if args.separate_critic:
        critic = Agent(S, scale=scale).to(dev)
        critic.load_state_dict(agent.state_dict())   # same start as the policy; only its value head is used
        opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr, eps=1e-5)
    vnet = critic if critic is not None else agent
    bc_d = None
    if args.bc_coef:
        bc_d = {k: np.load(os.path.join(args.bc_demos, f"{k}.npy"), mmap_mode="r") for k in ("map", "scal", "mask", "act")}
        bc_rng = np.random.default_rng(args.seed + 7919)
        assert args.bc_decay == "none" or args.total_steps, "--bc-decay linear needs --total-steps"

    def bc_loss():
        i = np.sort(bc_rng.choice(len(bc_d["act"]), args.bc_batch, replace=False))
        m_, s_, k_, a_ = (torch.from_numpy(np.ascontiguousarray(bc_d[k][i])).to(dev) for k in ("map", "scal", "mask", "act"))
        return nn.functional.cross_entropy(agent.masked(agent(m_, s_)[0], k_), a_)
    batch = N * T
    mb = batch // args.minibatches
    config = dict(vars(args), engine_core_tree=core, engine_commit=engine_path.ENGINE_COMMIT,
                  n_envs=N, batch=batch, minibatch=mb, n_scalar=S, n_actions=A,
                  action_names=E.ACTION_NAMES, reward_cfg=reward, recall_limit=recall_limit,
                  torch=torch.__version__, numpy=np.__version__, device=str(dev),
                  params=sum(p.numel() for p in agent.parameters()), scale=scale)
    json.dump(config, open(os.path.join(args.run_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(args.run_dir, "train.jsonl"), "a")

    def write(row):
        row = dict(row, ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
        log.write(json.dumps(row) + "\n")
        log.flush()

    b_map = torch.zeros((T, N, 4, 120, 32), dtype=torch.uint8, device=dev)
    b_sc = torch.zeros((T, N, S), device=dev)
    b_mask = torch.zeros((T, N, A), dtype=torch.bool, device=dev)
    b_act = torch.zeros((T, N), dtype=torch.long, device=dev)
    b_logp = torch.zeros((T, N), device=dev)
    b_rew = torch.zeros((T, N), device=dev)
    b_done = torch.zeros((T, N), device=dev)
    b_val = torch.zeros((T, N), device=dev)

    venv.reset()
    nmap, nsc, nmask = to_dev(venv.buf, dev)
    ndone = torch.zeros(N, device=dev)
    t0 = time.monotonic()
    last_val = t0
    last_ckpt = t0
    global_step = 0
    update = 0
    best_key = None
    recent = deque(maxlen=400)
    rejected_total = Counter()
    allowed_total = 0

    def run_val(tag):
        nonlocal best_key
        if vvenv is None:
            return
        tv = time.monotonic()
        agent.eval()
        # primary (selection, gate): sampled, fixed torch seed, one episode per seed; greedy secondary
        infos = []
        for k in range(max(1, args.val_samples)):
            infos += play(agent, vvenv, val_seeds, dev, greedy=False, sample_seed=args.val_sample_seed + k)
        greedy = play(agent, vvenv, val_seeds, dev, greedy=True) if args.val_sampled else None
        agent.train()
        if greedy is not None:
            write(dict(type="val_greedy", tag=tag, update=update, global_step=global_step,
                       wall_s=time.monotonic() - t0, **summarize(greedy)))
        s = summarize(infos)
        row81 = sum(i["max_row"] >= 81 for i in infos)
        key = ((s["arrivals"], row81, s["mean_haul"]) if args.val_samples > 1
               else (s["mean_haul"], s["arrivals"], s["mean_max_row"]))
        is_best = best_key is None or key > best_key
        if is_best:
            best_key = key
            save("best.pt")
        write(dict(type="val", tag=tag, update=update, global_step=global_step, wall_s=time.monotonic() - t0,
                   val_s=time.monotonic() - tv, best=is_best, row81=row81, val_samples=args.val_samples, **s,
                   per_seed=[dict(seed=i["seed"], outcome=i["outcome"], haul=i["haul"], max_row=i["max_row"],
                                  ticks=i["ticks"]) for i in infos]))

    def save(name):
        torch.save(dict(model=agent.state_dict(), optim=opt.state_dict(), update=update,
                        global_step=global_step, config=config,
                        critic=critic.state_dict() if critic is not None else None), os.path.join(args.run_dir, name))

    def done_training():
        if args.total_steps and global_step >= args.total_steps:
            return True
        if args.wall_min and time.monotonic() - t0 >= args.wall_min * 60:
            return True
        return False

    if args.val_at_start:
        run_val("init")
    n_updates_est = (args.total_steps // batch) if args.total_steps else None
    try:
        while not done_training():
            update += 1
            if args.anneal_lr and n_updates_est:
                frac = max(0.0, 1.0 - (update - 1) / n_updates_est)
                opt.param_groups[0]["lr"] = frac * args.lr
            elif args.anneal_lr and args.wall_min:
                frac = max(0.05, 1.0 - (time.monotonic() - t0) / (args.wall_min * 60))
                opt.param_groups[0]["lr"] = frac * args.lr
            if opt_v is not None:
                opt_v.param_groups[0]["lr"] = opt.param_groups[0]["lr"]
            tu = time.monotonic()
            t_env = 0.0
            ep_infos = []
            for t in range(T):
                b_map[t], b_sc[t], b_mask[t], b_done[t] = nmap, nsc, nmask, ndone
                with torch.no_grad():
                    logits, value = agent(nmap, nsc)
                    if critic is not None:
                        value = critic(nmap, nsc)[1]
                    dist = torch.distributions.Categorical(logits=agent.masked(logits, nmask))
                    a = dist.sample()
                b_act[t], b_logp[t], b_val[t] = a, dist.log_prob(a), value
                te = time.monotonic()
                venv.step_async(a.cpu().numpy())
                infos = venv.step_wait()
                t_env += time.monotonic() - te
                b_rew[t] = torch.from_numpy(venv.buf["rew"]).to(dev)
                ndone = torch.from_numpy(venv.buf["done"].astype(np.float32)).to(dev)
                nmap, nsc, nmask = to_dev(venv.buf, dev)
                for _, info in infos:
                    ep_infos.append(info)
                    recent.append(info)
                    rejected_total.update(info["rejected"])
                    allowed_total += info["steps"]
            global_step += N * T
            t_roll = time.monotonic() - tu

            # GAE
            with torch.no_grad():
                _, next_value = vnet(nmap, nsc)
                adv = torch.zeros_like(b_rew)
                last = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    if t == T - 1:
                        nonterm, nv = 1.0 - ndone, next_value
                    else:
                        nonterm, nv = 1.0 - b_done[t + 1], b_val[t + 1]
                    delta = b_rew[t] + args.gamma * nv * nonterm - b_val[t]
                    last = delta + args.gamma * args.gae_lambda * nonterm * last
                    adv[t] = last
                ret = adv + b_val
            adv_stats = dict(adv_std_raw=adv.std().item(), adv_absmean_raw=adv.abs().mean().item(),
                             ret_mean=ret.mean().item(), ret_std=ret.std().item(), v_mean=b_val.mean().item(),
                             rew_std=b_rew.std().item(), rew_nonzero=(b_rew != 0).float().mean().item())

            f_map, f_sc, f_mask = b_map.view(-1, 4, 120, 32), b_sc.view(-1, S), b_mask.view(-1, A)
            f_act, f_logp, f_adv, f_ret, f_val = (x.reshape(-1) for x in (b_act, b_logp, adv, ret, b_val))
            clipfracs, kls, kl_refs, bc_ces = [], [], [], []
            stop = False
            warm = update <= args.critic_warmup_updates
            bc_now = 0.0
            if bc_d is not None and not warm:
                bc_now = args.bc_coef
                if args.bc_decay == "linear":
                    span = max(1, n_updates_est - args.critic_warmup_updates)
                    bc_now = args.bc_coef * max(0.0, 1.0 - (update - args.critic_warmup_updates - 1) / span)
            for epoch in range(args.epochs):
                perm = torch.randperm(batch, device=dev)
                for start in range(0, batch, mb):
                    idx = perm[start:start + mb]
                    logits, v = agent(f_map[idx], f_sc[idx])
                    if critic is not None:
                        v = critic(f_map[idx], f_sc[idx])[1]
                    dist = torch.distributions.Categorical(logits=agent.masked(logits, f_mask[idx]))
                    newlogp = dist.log_prob(f_act[idx])
                    ent = dist.entropy().mean()
                    ratio = (newlogp - f_logp[idx]).exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - (newlogp - f_logp[idx])).mean()
                        kls.append(approx_kl.item())
                        clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())
                    a_ = f_adv[idx]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    vloss = 0.5 * ((v - f_ret[idx]) ** 2).mean()
                    loss = pg - args.ent_coef * ent + args.vf_coef * vloss
                    if ref is not None:
                        mk = f_mask[idx]
                        with torch.no_grad():
                            rlp = torch.log_softmax(ref.masked(ref(f_map[idx], f_sc[idx])[0], mk), -1)
                        lp = torch.log_softmax(agent.masked(logits, mk), -1)
                        kl_ref = torch.where(mk, rlp.exp() * (rlp - lp), torch.zeros_like(lp)).sum(-1).mean()
                        kl_refs.append(kl_ref.item())
                        if args.kl_coef and not warm:
                            loss = loss + args.kl_coef * kl_ref
                    if critic is not None:   # separate critic: its own loss and optimiser; the policy has no value loss
                        opt_v.zero_grad(set_to_none=True)
                        (args.vf_coef * vloss).backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                        opt_v.step()
                        if not warm:
                            ploss = pg - args.ent_coef * ent
                            if ref is not None and args.kl_coef:
                                ploss = ploss + args.kl_coef * kl_ref
                            if bc_now:
                                bce = bc_loss(); bc_ces.append(bce.item())
                                ploss = ploss + bc_now * bce
                            opt.zero_grad(set_to_none=True)
                            ploss.backward()
                            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                            opt.step()
                        continue
                    if bc_now:
                        bce = bc_loss(); bc_ces.append(bce.item())
                        loss = loss + bc_now * bce
                    if warm:   # critic warm-up: value loss only, and only the value head moves
                        loss = args.vf_coef * vloss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if warm:
                        for q in agent.parameters():
                            if id(q) not in v_params:
                                q.grad = None
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    opt.step()
                if args.target_kl and np.mean(kls) > args.target_kl:
                    stop = True
                    break
            with torch.no_grad():
                var_y = f_ret.var()
                ev = (1 - (f_ret - f_val).var() / var_y).item() if var_y > 0 else float("nan")
            t_upd = time.monotonic() - tu
            if update % args.log_every == 0:
                row = dict(type="train", update=update, global_step=global_step, wall_s=round(time.monotonic() - t0, 1),
                           sps=round(N * T / t_upd, 1), sps_rollout=round(N * T / t_roll, 1),
                           env_frac=round(t_env / t_roll, 3), lr=opt.param_groups[0]["lr"],
                           episodes=len(ep_infos), pg_loss=pg.item(), v_loss=vloss.item(), entropy=ent.item(),
                           approx_kl=float(np.mean(kls)), clipfrac=float(np.mean(clipfracs)), explained_var=ev,
                           kl_stop=stop, rew_mean=b_rew.mean().item(), **adv_stats,
                           **(dict(kl_ref=float(np.mean(kl_refs)), warmup=warm) if ref is not None or warm else {}),
                           **(dict(bc_coef_now=bc_now, bc_ce=float(np.mean(bc_ces)) if bc_ces else None) if bc_d is not None else {}),
                           rejected=dict(rejected_total), allowed_steps=allowed_total)
                if ep_infos:
                    s = summarize(ep_infos)
                    row.update(ep_mean_shaped_return=float(np.mean([i["shaped_return"] for i in ep_infos])),
                               ep_arrival_rate=s["arrival_rate"], ep_mean_haul=s["mean_haul"],
                               ep_mean_max_row=s["mean_max_row"], ep_mean_ticks=s["mean_ticks"],
                               ep_mean_steps=float(np.mean([i["steps"] for i in ep_infos])),
                               ep_mean_earned=s["mean_earned"], ep_outcomes=s["outcomes"],
                               ep_recalls=s["recalls"],
                               ep_max_row_p90=float(np.percentile([i["max_row"] for i in ep_infos], 90)),
                               ep_max_row_max=int(max(i["max_row"] for i in ep_infos)),
                           ep_frac_shield1_or_row81=float(np.mean([i["tiers"][3] >= 1 or i["max_row"] > 81
                                                                  for i in ep_infos])),
                           ep_frac_shield1=float(np.mean([i["tiers"][3] >= 1 for i in ep_infos])),
                           ep_frac_row81=float(np.mean([i["max_row"] > 81 for i in ep_infos])))
                write(row)
            if time.monotonic() - last_val >= args.val_every_min * 60:
                run_val("periodic")
                last_val = time.monotonic()
            if time.monotonic() - last_ckpt >= args.ckpt_every_min * 60:
                save(f"ckpt_{update:06d}.pt")
                last_ckpt = time.monotonic()

        save("final.pt")
        run_val("final")
        write(dict(type="end", update=update, global_step=global_step, wall_s=time.monotonic() - t0,
                   worker_stats=venv.stats()))
    finally:
        venv.close()
        if vvenv is not None:
            vvenv.close()


from rl.model import Agent  # noqa: E402

if __name__ == "__main__":
    main()
