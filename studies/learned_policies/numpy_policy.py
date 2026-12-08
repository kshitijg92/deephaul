"""NumPy forward pass of rl/model.py's Agent (the feed-forward actor-critic), float32, batch of one, and a greedy player.

It lets the rechecks run the networks without torch. It matches torch on CPU exactly in the games checked
(see the study READMEs); GPU play (TF32 convolutions) can pick a different action on near-ties."""
import numpy as np

R = 12
OOB = 12
H, W = 120, 32
N_TCODE, N_OCODE = 13, 7
TABLE_LEN = N_TCODE * 3 + N_OCODE * 2
SHIELD_OFFSET = 19 + 6 + 3 * 5


def _conv(x, w, b, stride):
    """x (C,H,W), w (O,C,3,3), padding 1."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))[:, ::stride, ::stride]
    out = np.einsum("chwij,ocij->ohw", win, w, optimize=True)
    return out + b[:, None, None]


def _relu(x):
    return np.maximum(x, 0, dtype=np.float32)


class Net:
    def __init__(self, sd):
        self.p = {k: np.asarray(v, dtype=np.float32) if k != "ar" else np.asarray(v) for k, v in sd.items()}
        self.S = self.p["scal.0.weight"].shape[1]

    def features(self, mp, sc):
        p = self.p
        x = int(np.round(np.float32(sc[0]) * np.float32(31)))
        y = int(np.round(np.float32(sc[1]) * np.float32(119)))
        m = mp.astype(np.int64)
        terr = np.pad(m[0], R, constant_values=OOB)
        rest = np.pad(m[1:], ((0, 0), (R, R), (R, R)))
        win = np.concatenate([terr[None], rest], 0)[:, y:y + 2 * R + 1, x:x + 2 * R + 1]
        tc, oc = win[0], win[1]
        hp, ht = win[2].astype(np.float32), win[3].astype(np.float32)
        tab = sc[self.S - TABLE_LEN:]
        ttab = tab[:N_TCODE * 3].reshape(N_TCODE, 3)
        otab = tab[N_TCODE * 3:].reshape(N_OCODE, 2)
        tcost = ttab[tc]                       # (25,25,3)
        oval = otab[oc]                        # (25,25,2)
        shield = np.float32((sc[SHIELD_OFFSET:SHIELD_OFFSET + 5] * np.arange(5, dtype=np.float32)).sum(dtype=np.float32))
        rows = y + p["ar"]
        heat = p["heat"][rows]
        n = 2 * R + 1
        deficit = np.broadcast_to((np.clip(heat - shield, 0, 3) / np.float32(3))[:, None], (n, n))
        sealed = ((oc > 0) & (heat[:, None] > shield)).astype(np.float32)
        depth = np.broadcast_to(((rows - R).astype(np.float32) / np.float32(119.0))[:, None], (n, n))
        crop = np.concatenate([
            np.eye(N_TCODE, dtype=np.float32)[tc].transpose(2, 0, 1),
            np.eye(N_OCODE, dtype=np.float32)[oc][..., 1:].transpose(2, 0, 1),
            np.stack([(ht > 0).astype(np.float32), (hp > 0).astype(np.float32), hp / np.maximum(ht, 1)]),
            tcost.transpose(2, 0, 1), oval.transpose(2, 0, 1),
            np.stack([deficit, sealed, depth])], 0).astype(np.float32)
        t_full, o_full = m[0], m[1]
        val_full = otab[:, 0][o_full]
        pos = np.zeros((H, W), np.float32)
        pos[y, x] = 1.0
        g = np.stack([
            (t_full == 0), (t_full == 1) | (t_full >= 10), (t_full >= 2) & (t_full <= 8), (t_full == 9),
            (o_full > 0)], 0).astype(np.float32)
        g = np.concatenate([g, val_full[None].astype(np.float32), (mp[2] > 0)[None].astype(np.float32),
                            (mp[3] > 0)[None].astype(np.float32), pos[None] * np.float32(16.0)], 0)
        g = g.reshape(9, H // 4, 4, W // 4, 4).mean(axis=(2, 4), dtype=np.float32)
        return crop, g

    def forward(self, mp, sc):
        p = self.p
        sc = np.asarray(sc, dtype=np.float32)
        crop, g = self.features(mp, sc)
        c = _relu(_conv(crop, p["crop.0.weight"], p["crop.0.bias"], 1))
        c = _relu(_conv(c, p["crop.2.weight"], p["crop.2.bias"], 2))
        c = _relu(_conv(c, p["crop.4.weight"], p["crop.4.bias"], 2))
        c = _relu(p["crop.7.weight"] @ c.reshape(-1) + p["crop.7.bias"])
        q = _relu(_conv(g, p["glob.0.weight"], p["glob.0.bias"], 1))
        q = _relu(_conv(q, p["glob.2.weight"], p["glob.2.bias"], 2))
        q = _relu(p["glob.5.weight"] @ q.reshape(-1) + p["glob.5.bias"])
        s = _relu(p["scal.0.weight"] @ sc + p["scal.0.bias"])
        s = _relu(p["scal.2.weight"] @ s + p["scal.2.bias"])
        h = _relu(p["trunk.0.weight"] @ np.concatenate([c, q, s]) + p["trunk.0.bias"])
        return p["pi.weight"] @ h + p["pi.bias"], float((p["v.weight"] @ h + p["v.bias"])[0])


def load_npz(path):
    """A state dict (learned weights plus the fixed buffers heat and ar) from an .npz."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def play_greedy(net, cfg, seed):
    """One greedy game on the RL environment (rl/env.py) with the config's recall limit and reward settings."""
    from rl import env as E
    env = E.DeepHaulEnv(recall_limit=cfg["recall_limit"], reward=E.RewardCfg(**cfg["reward_cfg"]))
    env.reset(int(seed))
    mp = np.zeros((E.MAP_CH, E.H, E.W), np.uint8)
    sc = np.zeros(E.scalar_len(), np.float32)
    mk = np.zeros(E.A, bool)
    while True:
        env.write_obs(mp, sc, mk)
        logits, _ = net.forward(mp, sc)
        logits = np.where(mk, logits, np.float32(-1e9))
        _, done, info = env.step(int(np.argmax(logits)))
        if done:
            return dict(seed=str(seed), outcome=info["outcome"], haul=info["haul"], ticks=info["ticks"],
                        steps=info["steps"], max_row=info["max_row"])
