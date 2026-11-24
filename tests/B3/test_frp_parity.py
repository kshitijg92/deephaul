"""Parity of the FRP's no-evidence map proposals with the real generator (R2c).

Real maps come from deephaul.core.worldgen on dev seeds 17,000,000 onwards (never 0-31, the
RL validation seeds or the R1 seeds). Proposals come from frp_sampler.Sampler with nothing
observed, weighted by their normalised importance weights. Compared statistics:

- the frequency of vent provinces;
- ore counts per type, pooled and per province;
- lode blob sizes (mean and distribution) and lode ore per province;
- vent seam presence, size distribution and ore per row 78-81;
- ore in the heat rows 70-81 and in the core rows 82+, per province;
- core vein sizes on dense maps.

Means are compared by a two-sample z score from both samples' standard errors (|z| <= 4); a
distribution over a small support is compared category by category the same way (its total
variation distance is reported, not bounded). The bound is checked on a
generator-versus-generator split (test_generator_split_passes), and a sampler forced to the
dense province must fail them (test_negative_control_forced_dense).

Run: pytest -s tests/B3/test_frp_parity.py   (about a minute).
"""
import numpy as np
import pytest

from deephaul.core import engine

DEV0 = 17_000_000
N_REAL = 1000
N_PROPOSALS = 1000
Z_MAX = 4.0
BETA = 0.6219851147417046
SEAM_ID = 13           # vent maps: the 13th and last blob; dense maps: 13 and 14 are core veins
HEAT = slice(70, 82)
SEAM = slice(78, 82)
CORE = slice(82, None)


class Maps:
    """Per-map statistics of one sample of maps, with importance weights."""
    KEYS = ("weight", "vent", "ore", "lode_sizes", "lode_ore", "seam_size", "seam_ore", "seam_rows",
            "core_sizes", "heat_ore", "deep_ore")

    def __init__(self):
        for key in self.KEYS:
            setattr(self, key, [])

    def add(self, ore, blobs, vent, weight=1.0):
        sizes = np.bincount(blobs.ravel(), minlength=15)
        lode = (blobs >= 7) & (blobs <= 12)
        seam = (blobs == SEAM_ID) & bool(vent)
        self.weight.append(weight)
        self.vent.append(int(vent))
        self.ore.append(np.bincount(ore.ravel(), minlength=7)[1:])
        self.lode_sizes.append(sizes[7:13])
        self.lode_ore.append(int((lode & (ore > 0)).sum()))
        self.seam_size.append(int(seam.sum()))
        self.seam_ore.append(int((seam & (ore > 0)).sum()))
        self.seam_rows.append((seam & (ore > 0))[SEAM].sum(axis=1))
        self.core_sizes.append(np.zeros(2, int) if vent else sizes[13:15])
        self.heat_ore.append(int((ore[HEAT] > 0).sum()))
        self.deep_ore.append(int((ore[CORE] > 0).sum()))

    def subset(self, index):
        out = Maps()
        for key in self.KEYS:
            setattr(out, key, [getattr(self, key)[i] for i in index])
        return out

    def arrays(self):
        out = {k: np.asarray(getattr(self, k)) for k in self.KEYS}
        out["weight"] = out["weight"] / out["weight"].sum()
        return out


def real_maps(seeds):
    cfg = engine.make_config()
    maps = Maps()
    for seed in seeds:
        world = engine.generate_world(seed, cfg)
        maps.add(world.ore0, world.vein_id0, int(world.vein_id0.max()) == SEAM_ID)
    return maps


def proposal_maps(sampler_module, rules, n, seed, forced=None):
    p = rules.profile("default")
    blank = np.zeros((p.height, p.width), np.uint8)
    sampler = sampler_module.Sampler(blank, blank.copy(), p, BETA)
    if forced is not None:
        sampler.forced = forced
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n:
        g = sampler.draw(rng)
        if g is not None:
            draws.append(g)
    logs = np.array([g.log_weight for g in draws])
    maps = Maps()
    for g, w in zip(draws, np.exp(logs - logs.max())):
        maps.add(g.ore, g.blobs, g.vent, float(w))
    return maps


def _mean_se(x, w):
    x = np.asarray(x, float)
    mean = np.average(x, weights=w, axis=0)
    var = np.average((x - mean) ** 2, weights=w, axis=0)
    return mean, np.sqrt(var * np.sum(w ** 2) / np.sum(w) ** 2)


def compare(a, b):
    """Every check between two samples: (rows for the report, failures)."""
    A, B = a.arrays(), b.arrays()
    rows, failures = [], []

    def z(name, xa, wa, xb, wb):
        if not len(xa) or not len(xb):
            rows.append((name, "-", "-", np.inf))
            failures.append((name, "empty sample"))
            return
        (ma, sa), (mb, sb) = _mean_se(xa, wa), _mean_se(xb, wb)
        diff, se = np.atleast_1d(np.abs(ma - mb)), np.atleast_1d(np.hypot(sa, sb))
        score = float(np.max(np.where(se > 0, diff / np.maximum(se, 1e-12), np.where(diff > 0, np.inf, 0.))))
        rows.append((name, np.round(np.atleast_1d(ma), 3).tolist(), np.round(np.atleast_1d(mb), 3).tolist(), score))
        if score > Z_MAX:
            failures.append((name, f"z={score:.2f}"))

    def tv(name, xa, wa, xb, wb, support):
        """A distribution over a small support: per-category z scores (the bound) and the TV distance."""
        support = list(support)
        onehot = lambda x: (np.asarray(x)[:, None] == np.asarray(support)[None, :]).astype(float)
        z(name, onehot(xa), wa, onehot(xb), wb)
        if len(xa) and len(xb):
            ha, hb = (np.average(onehot(x), weights=w, axis=0) for x, w in ((xa, wa), (xb, wb)))
            name, ma, mb, score = rows[-1]
            rows[-1] = (name + f" [tv {0.5 * np.abs(ha - hb).sum():.3f}]", ma, mb, score)

    z("vent frequency", A["vent"], A["weight"], B["vent"], B["weight"])
    z("ore per type, ids 1-6 (pooled)", A["ore"], A["weight"], B["ore"], B["weight"])
    for vent, label in ((0, "dense"), (1, "vent")):
        ia, ib = A["vent"] == vent, B["vent"] == vent
        wa, wb = A["weight"][ia], B["weight"][ib]
        z(f"ore per type, ids 1-6 ({label})", A["ore"][ia], wa, B["ore"][ib], wb)
        la, lb = A["lode_sizes"][ia].ravel(), B["lode_sizes"][ib].ravel()
        z(f"lode blob size ({label})", la, np.repeat(wa, 6), lb, np.repeat(wb, 6))
        tv(f"lode blob size distribution ({label})", la, np.repeat(wa, 6), lb, np.repeat(wb, 6),
           range(4, 8) if vent else range(14, 29))
        z(f"lode ore ({label})", A["lode_ore"][ia], wa, B["lode_ore"][ib], wb)
        z(f"ore tiles in rows 70-81 ({label})", A["heat_ore"][ia], wa, B["heat_ore"][ib], wb)
        z(f"ore tiles in rows 82+ ({label})", A["deep_ore"][ia], wa, B["deep_ore"][ib], wb)
        if vent:
            z("seam present (vent)", A["seam_ore"][ia] > 0, wa, B["seam_ore"][ib] > 0, wb)
            tv("seam size distribution (vent)", A["seam_size"][ia], wa, B["seam_size"][ib], wb, range(3, 6))
            z("seam ore per row 78-81 (vent)", A["seam_rows"][ia], wa, B["seam_rows"][ib], wb)
        else:
            z("upper, lower core vein size (dense)", A["core_sizes"][ia], wa, B["core_sizes"][ib], wb)
    return rows, failures


def report(rows):
    return "\n".join(f"{name:38s} {a} | {b} | {s:.3f}" for name, a, b, s in rows)


@pytest.fixture(scope="module")
def real():
    return real_maps(range(DEV0, DEV0 + N_REAL))


@pytest.fixture(scope="module")
def proposals(frp):
    return proposal_maps(frp.sampler, frp.rules, N_PROPOSALS, 20261124)


def test_prior_entry_matches_generator(frp):
    """The bundle's province facts reproduce the generator's constants."""
    from deephaul.core import constants as C
    s = frp.sampler
    assert s.VENT_PRIOR * 1000 == C.PROVINCE_VENT_PERMILLE
    assert s.SPECS == (C.VEIN_SPEC, C.VEIN_SPEC_VENT)
    assert s.SCATTER == (C.SCATTER_PERMILLE, C.SCATTER_PERMILLE_VENT)
    assert s.LODE_MIX == C.VEIN_SPEC[2][4]


def test_generator_split_passes(real):
    """Calibration of the bounds: two halves of the real maps pass every check."""
    rows, failures = compare(real.subset(range(N_REAL // 2)), real.subset(range(N_REAL // 2, N_REAL)))
    assert not failures, report(rows)


def test_proposals_match_generator(real, proposals):
    rows, failures = compare(real, proposals)
    w = proposals.arrays()["weight"]
    print("\nstatistic | generator | proposals | z or tv\n" + report(rows))
    print(f"proposal ESS {1 / np.sum(w ** 2):.1f} of {N_PROPOSALS}")
    assert not failures, failures


def test_structural_exclusions(proposals):
    """Exact consequences of the province rules hold on every proposal."""
    P = proposals.arrays()
    dense, vent = P["vent"] == 0, P["vent"] == 1
    assert dense.any() and vent.any()
    assert (P["heat_ore"][dense] == 0).all()                     # no dense ore in rows 70-81
    assert (P["deep_ore"][vent] == 0).all()                      # no core veins or core scatter
    assert (P["heat_ore"][vent] == P["seam_ore"][vent]).all()    # vent rows 70-81 hold only the seam
    assert ((P["seam_size"][vent] >= 3) & (P["seam_size"][vent] <= 5)).all()
    assert ((P["lode_sizes"][vent] >= 4) & (P["lode_sizes"][vent] <= 7)).all()
    assert ((P["lode_sizes"][dense] >= 14) & (P["lode_sizes"][dense] <= 28)).all()


def test_negative_control_forced_dense(frp, real):
    """A sampler that never proposes the vent province fails the comparison."""
    _, failures = compare(real, proposal_maps(frp.sampler, frp.rules, 400, 7, forced=0))
    names = {name for name, _ in failures}
    assert {"vent frequency", "ore per type, ids 1-6 (pooled)", "seam present (vent)"} <= names, failures
