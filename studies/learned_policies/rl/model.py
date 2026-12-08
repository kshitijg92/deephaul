"""Actor-critic network. Observation features are built on the GPU from compact public arrays.

Inputs per env (from rl/env.py:encode): map (4,120,32) uint8 = known terrain code, known ore
code, min(hz_pos,255), min(hz_tot,255); scalars (S,) float32 (rig, budgets, price/burn knowledge,
counters, and per-code dig-cost / ore-value tables at the end).

Three branches:
  crop   - egocentric (2R+1)^2 window of the known map (terrain/ore embeddings, scan readings,
           known dig ticks and fuel bounds for the active bit, known ore value and mass, heat
           deficit and sealed-ore flags per row, absolute depth);
  global - the whole known map average-pooled 4x4 to 30x8 (unknown/open/solid/keel, ore, value,
           scan flags, rig position);
  scalar - MLP on the scalar vector.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from rl import env as E
from deephaul.core import constants as C

R = 12
OOB = 12
_PROF = C.profile("default")
HEAT = torch.tensor([C.heat_level(y, _PROF) for y in range(E.H)], dtype=torch.float32)


def _shield_offset() -> int:
    # position of the shield-tier one-hot inside the scalar vector (see env._scalars)
    return 19 + 6 + 3 * 5


def layer_init(layer, std=2 ** 0.5, bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, n_scalar: int, n_actions: int = E.A, width: int = 512, scale: int = 1):
        # scale multiplies every channel and hidden width (behaviour-cloning size arm);
        # scale 1 builds the standard network, layer for layer.
        super().__init__()
        self.S = n_scalar
        k = scale
        width = width * k
        c_crop = E.N_TCODE + (E.N_OCODE - 1) + 3 + 3 + 2 + 3
        self.crop = nn.Sequential(
            layer_init(nn.Conv2d(c_crop, 32 * k, 3, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32 * k, 64 * k, 3, stride=2, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(64 * k, 64 * k, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten(), layer_init(nn.Linear(64 * k * 7 * 7, 256 * k)), nn.ReLU())
        c_glob = 9
        self.glob = nn.Sequential(
            layer_init(nn.Conv2d(c_glob, 32 * k, 3, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32 * k, 32 * k, 3, stride=2, padding=1)), nn.ReLU(),
            nn.Flatten(), layer_init(nn.Linear(32 * k * 15 * 4, 128 * k)), nn.ReLU())
        self.scal = nn.Sequential(layer_init(nn.Linear(n_scalar, 256 * k)), nn.ReLU(),
                                  layer_init(nn.Linear(256 * k, 128 * k)), nn.ReLU())
        self.trunk = nn.Sequential(layer_init(nn.Linear((256 + 128 + 128) * k, width)), nn.ReLU())
        self.pi = layer_init(nn.Linear(width, n_actions), std=0.01)
        self.v = layer_init(nn.Linear(width, 1), std=1.0)
        self.register_buffer("heat", torch.cat([torch.zeros(R), HEAT, torch.zeros(R)]))
        ar = torch.arange(2 * R + 1)
        self.register_buffer("ar", ar)

    def _features(self, mp: torch.Tensor, sc: torch.Tensor):
        B = mp.shape[0]
        dev = mp.device
        x = torch.round(sc[:, 0] * 31).long()
        y = torch.round(sc[:, 1] * 119).long()
        Hp, Wp = E.H + 2 * R, E.W + 2 * R
        m = mp.long()
        terr = F.pad(m[:, 0], (R, R, R, R), value=OOB)
        rest = F.pad(m[:, 1:], (R, R, R, R), value=0)
        padded = torch.cat([terr[:, None], rest], 1).view(B, 4, Hp * Wp)
        idx = (y[:, None, None] + self.ar[None, :, None]) * Wp + (x[:, None, None] + self.ar[None, None, :])
        L = (2 * R + 1) ** 2
        win = torch.gather(padded, 2, idx.view(B, 1, L).expand(B, 4, L)).view(B, 4, 2 * R + 1, 2 * R + 1)
        tc, oc, hp, ht = win[:, 0], win[:, 1], win[:, 2].float(), win[:, 3].float()
        tab = sc[:, self.S - E.TABLE_LEN:]
        ttab = tab[:, :E.N_TCODE * 3].view(B, E.N_TCODE, 3)
        otab = tab[:, E.N_TCODE * 3:].view(B, E.N_OCODE, 2)
        flat_t = tc.view(B, L)
        tcost = torch.gather(ttab, 1, flat_t[:, :, None].expand(B, L, 3))           # (B,L,3)
        oval = torch.gather(otab, 1, oc.view(B, L)[:, :, None].expand(B, L, 2))     # (B,L,2)
        so = _shield_offset()
        shield = (sc[:, so:so + 5] * torch.arange(5, device=dev)).sum(1)           # (B,)
        rows = y[:, None] + self.ar[None, :]                                        # padded row index
        heat = self.heat[rows]                                                      # (B,2R+1)
        deficit = ((heat - shield[:, None]).clamp(0, 3) / 3)[:, :, None].expand(B, 2 * R + 1, 2 * R + 1)
        sealed = ((oc > 0) & (heat[:, :, None] > shield[:, None, None])).float()
        depth = ((rows - R).float() / 119.0)[:, :, None].expand(B, 2 * R + 1, 2 * R + 1)
        crop = torch.cat([
            F.one_hot(tc, E.N_TCODE).permute(0, 3, 1, 2).float(),
            F.one_hot(oc, E.N_OCODE)[..., 1:].permute(0, 3, 1, 2).float(),
            torch.stack([(ht > 0).float(), (hp > 0).float(), hp / ht.clamp(min=1)], 1),
            tcost.permute(0, 2, 1).reshape(B, 3, 2 * R + 1, 2 * R + 1),
            oval.permute(0, 2, 1).reshape(B, 2, 2 * R + 1, 2 * R + 1),
            torch.stack([deficit, sealed, depth], 1)], 1)
        # global
        t_full, o_full = m[:, 0], m[:, 1]
        val_full = torch.gather(otab[:, :, 0], 1, o_full.view(B, -1)).view(B, E.H, E.W)
        pos = torch.zeros(B, E.H * E.W, device=dev)
        pos.scatter_(1, (y * E.W + x)[:, None], 1.0)
        g = torch.stack([
            (t_full == 0).float(), ((t_full == 1) | (t_full >= 10)).float(),
            ((t_full >= 2) & (t_full <= 8)).float(), (t_full == 9).float(),
            (o_full > 0).float(), val_full, (mp[:, 2] > 0).float(), (mp[:, 3] > 0).float(),
            pos.view(B, E.H, E.W) * 16.0], 1)
        g = F.avg_pool2d(g, 4)
        return crop, g

    def forward(self, mp, sc):
        crop, g = self._features(mp, sc)
        h = torch.cat([self.crop(crop), self.glob(g), self.scal(sc)], 1)
        h = self.trunk(h)
        return self.pi(h), self.v(h).squeeze(-1)

    @staticmethod
    def masked(logits, mask):
        return logits.masked_fill(~mask, -1e9)


class RecurrentAgent(Agent):
    """Agent with a GRU between the trunk and the heads. The feature branches and trunk are the
    standard network's; the GRU (hidden = trunk width) carries state through a game. Feed-forward forward() is
    not used for play: use step() with a per-env hidden state, or forward_seq() for training on whole chunks."""
    recurrent = True

    def __init__(self, n_scalar: int, n_actions: int = E.A, width: int = 512, scale: int = 1):
        super().__init__(n_scalar, n_actions, width, scale)
        self.hidden = width * scale
        self.gru = nn.GRU(self.hidden, self.hidden, batch_first=True)

    def _trunk(self, mp, sc):
        crop, g = self._features(mp, sc)
        return self.trunk(torch.cat([self.crop(crop), self.glob(g), self.scal(sc)], 1))

    def init_hidden(self, n: int, device) -> torch.Tensor:
        return torch.zeros(1, n, self.hidden, device=device)

    def step(self, mp, sc, h):
        x = self._trunk(mp, sc).unsqueeze(1)                 # (B, 1, H)
        y, h = self.gru(x, h)
        y = y.squeeze(1)
        return self.pi(y), self.v(y).squeeze(-1), h

    def forward_seq(self, mp, sc, h):
        """mp (B, L, 4, H, W), sc (B, L, S), h (1, B, H) -> logits (B, L, A), values (B, L), h."""
        B, L = sc.shape[:2]
        x = self._trunk(mp.flatten(0, 1), sc.flatten(0, 1)).view(B, L, -1)
        y, h = self.gru(x, h)
        return self.pi(y), self.v(y).squeeze(-1), h

    def forward(self, mp, sc):
        raise RuntimeError("RecurrentAgent: use step() or forward_seq() with a hidden state")
