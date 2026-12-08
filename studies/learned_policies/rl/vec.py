"""Multiprocessing vector env over shared memory. Workers step their slots; the main process
does batched inference on the GPU.

Training mode: each slot auto-resets. A worker keeps a pool of generated worlds (generation is
~20 ms; initial_state on a cached world is ~0.02 ms). On each reset it generates a fresh world
from its own disjoint seed stream with probability fresh_prob (always while the pool is filling),
otherwise it replays a uniformly chosen pooled world. Training seeds are
TRAIN_BASE + k * n_workers + worker_id, all in [10_000_000, 20_000_000).

Eval mode: `assign(seeds)` puts one seed per slot; a finished slot goes idle (mask = action 0
only, ignored by the caller) until the next assign.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from multiprocessing import shared_memory

import numpy as np

TRAIN_BASE = 10_000_000
VAL_BASE = 20_000_000
R1_SEEDS = (355464386698371550, 6586889754634354150, 6512461735687360041, 7225987709779652640,
            5255933266679340292, 7232494565963692625, 4778693756383159972, 4907329340975224702,
            1446832003221204222, 544141320441137557, 5327315710784119553, 5365399989099378302,
            3341847396061438903, 9052160405723337084, 5584400935043824303, 4888384186593170927)


def _arrays(names, n, S, A):
    specs = dict(map=((n, 4, 120, 32), np.uint8), scal=((n, S), np.float32), mask=((n, A), np.bool_),
                 rew=((n,), np.float32), done=((n,), np.bool_), act=((n,), np.int64))
    out, shms = {}, []
    for key, (shape, dt) in specs.items():
        shm = shared_memory.SharedMemory(name=names[key])
        shms.append(shm)
        out[key] = np.ndarray(shape, dtype=dt, buffer=shm.buf)
    return out, shms


def _worker(wid, n_workers, slots, names, n, S, A, opts, conn):
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    import sys
    sys.dont_write_bytecode = True
    from rl import env as E
    from deephaul.core import engine
    buf, shms = _arrays(names, n, S, A)
    rc = E.RewardCfg(**opts["reward"])
    envs = [E.DeepHaulEnv(recall_limit=opts["recall_limit"], reward=rc) for _ in slots]
    cfg = envs[0].cfg
    rng = np.random.default_rng(opts["rng_seed"] * 1000 + wid)
    pool: list[tuple[int, object]] = []
    k_next = [0]
    world_cache: dict[int, object] = {}
    active = [False] * len(slots)
    train = opts["mode"] == "train"
    gen_s = [0.0]

    def fresh():
        seed = TRAIN_BASE + opts["seed_offset"] + k_next[0] * n_workers + wid
        assert TRAIN_BASE <= seed < VAL_BASE
        k_next[0] += 1
        t = time.perf_counter()
        w = engine.generate_world(seed, cfg)
        gen_s[0] += time.perf_counter() - t
        return seed, w

    def new_train_episode(j):
        if len(pool) < opts["pool_size"]:
            seed, w = fresh()
            pool.append((seed, w))
        elif rng.random() < opts["fresh_prob"]:
            seed, w = fresh()
            pool[int(rng.integers(len(pool)))] = (seed, w)
        else:
            seed, w = pool[int(rng.integers(len(pool)))]
        envs[j].reset_world(w, seed)
        active[j] = True

    def write(j):
        s = slots[j]
        if active[j]:
            envs[j].write_obs(buf["map"][s], buf["scal"][s], buf["mask"][s])
        else:
            buf["mask"][s] = False
            buf["mask"][s, 0] = True

    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                for j in range(len(slots)):
                    if train:
                        new_train_episode(j)
                    else:
                        active[j] = False
                    write(j)
                conn.send(None)
            elif cmd == "assign":          # eval: arg = {slot: seed}
                for j, s in enumerate(slots):
                    seed = arg.get(s)
                    if seed is None:
                        active[j] = False
                    else:
                        w = world_cache.get(seed)
                        if w is None:
                            w = world_cache[seed] = engine.generate_world(seed, cfg)
                        envs[j].reset_world(w, seed)
                        active[j] = True
                    buf["done"][s] = False
                    buf["rew"][s] = 0.0
                    write(j)
                conn.send(None)
            elif cmd == "step":
                infos = []
                for j, s in enumerate(slots):
                    if not active[j]:
                        buf["rew"][s] = 0.0
                        buf["done"][s] = False
                        continue
                    r, done, info = envs[j].step(int(buf["act"][s]))
                    buf["rew"][s] = r
                    buf["done"][s] = done
                    if done:
                        infos.append((s, info))
                        if train:
                            new_train_episode(j)
                        else:
                            active[j] = False
                    write(j)
                conn.send(infos)
            elif cmd == "stats":
                conn.send(dict(wid=wid, seeds_generated=k_next[0], pool=len(pool), gen_s=gen_s[0]))
            elif cmd == "close":
                break
    finally:
        for shm in shms:
            shm.close()


class VecEnv:
    def __init__(self, n_workers: int, envs_per_worker: int, mode: str = "train",
                 recall_limit=None, reward: dict | None = None, pool_size: int = 32,
                 fresh_prob: float = 0.25, rng_seed: int = 0, seed_offset: int = 0):
        from rl import env as E
        self.n = n_workers * envs_per_worker
        self.S, self.A = E.scalar_len(), E.A
        specs = dict(map=(self.n * 4 * 120 * 32, 1), scal=(self.n * self.S, 4), mask=(self.n * self.A, 1),
                     rew=(self.n, 4), done=(self.n, 1), act=(self.n, 8))
        self._shm = {k: shared_memory.SharedMemory(create=True, size=max(1, a * b)) for k, (a, b) in specs.items()}
        names = {k: v.name for k, v in self._shm.items()}
        self.buf, _ = {}, None
        shapes = dict(map=((self.n, 4, 120, 32), np.uint8), scal=((self.n, self.S), np.float32),
                      mask=((self.n, self.A), np.bool_), rew=((self.n,), np.float32),
                      done=((self.n,), np.bool_), act=((self.n,), np.int64))
        for k, (shape, dt) in shapes.items():
            self.buf[k] = np.ndarray(shape, dtype=dt, buffer=self._shm[k].buf)
        opts = dict(mode=mode, recall_limit=recall_limit, reward=reward or {}, pool_size=pool_size,
                    fresh_prob=fresh_prob, rng_seed=rng_seed, seed_offset=seed_offset)
        ctx = mp.get_context("forkserver")
        self.conns, self.procs = [], []
        for w in range(n_workers):
            slots = list(range(w * envs_per_worker, (w + 1) * envs_per_worker))
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(w, n_workers, slots, names, self.n, self.S, self.A, opts, child),
                            daemon=True)
            p.start()
            child.close()   # so recv() raises EOFError if the worker dies instead of blocking forever
            self.conns.append(parent)
            self.procs.append(p)
        self.mode = mode

    def _recv(self, i, timeout=600.0):
        """Receive from worker i; raise (never hang) if it died or stopped answering."""
        c = self.conns[i]
        if not c.poll(timeout):
            raise RuntimeError(f"vec worker {i} gave no reply in {timeout:.0f} s "
                               f"(alive={self.procs[i].is_alive()}, exitcode={self.procs[i].exitcode})")
        try:
            return c.recv()
        except (EOFError, ConnectionResetError, BrokenPipeError):
            raise RuntimeError(f"vec worker {i} died (exitcode={self.procs[i].exitcode})") from None

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        for i in range(len(self.conns)):
            self._recv(i)

    def assign(self, seeds: list[int]):
        """Eval mode: slot i plays seeds[i]; slots beyond len(seeds) idle."""
        mapping = {i: int(s) for i, s in enumerate(seeds)}
        assert len(mapping) <= self.n
        for c in self.conns:
            c.send(("assign", mapping))
        for i in range(len(self.conns)):
            self._recv(i)

    def step_async(self, actions: np.ndarray):
        self.buf["act"][:] = actions
        for c in self.conns:
            c.send(("step", None))

    def step_wait(self):
        infos = []
        for i in range(len(self.conns)):
            infos.extend(self._recv(i))
        return infos

    def stats(self):
        for c in self.conns:
            c.send(("stats", None))
        return [self._recv(i) for i in range(len(self.conns))]

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        for shm in self._shm.values():
            shm.close()
            shm.unlink()
