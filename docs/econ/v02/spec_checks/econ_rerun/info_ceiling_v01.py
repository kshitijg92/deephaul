"""Information ceiling of clause 1, estimated with the spec's own abstract model (docs/econ/econ_check.py).

Question: how close to the CLAIRVOYANT reference can ANY non-clairvoyant agent get, even one that reasons
perfectly?  If that ceiling is below 0.90, clause 1 cannot be TRUE whatever the expert does.

Conditions per hidden-rule draw (same expected map as econ_check.py):
  clair      : full map, no scans, zero hazard hits (the planner knows every flag), true prices, best upgrade plan.
  info_full  : full map, scans rings (pays scan ticks, takes false-negative hits), prices from assays then first
               sale, best upgrade plan chosen with hindsight (GENEROUS), true burns (GENEROUS), clairvoyant gate
               consumables (GENEROUS) and, separately, the gate premium of the spec's own recon-dip policy.
  info_fog   : as info_full but fogged (discovery by scanning).
Hindsight plan choice, true burns and the exact retreat rule favour the agent; the hazard policy (one ring scan,
6 ring tiles touched, no repeat scans or charges) is the model's own and NOT generous, so a zero-hazard
sensitivity row is printed too.

Run: .venv/bin/python -B info_ceiling.py [n_draws]
"""
from __future__ import annotations

import contextlib
import io
import sys
from math import ceil

import numpy as np

sys.path.insert(0, str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "deephaul" / "__init__.py").is_file()) / "docs" / "econ"))
import econ_check as ec  # noqa: E402
from v0_constants import (CONSUMABLES, FUEL_CELL_FU, HEAT_RATE, KIT_HP, SCANNER, TERRAIN,  # noqa: E402
                          UPGRADES, assay_interval, dig_ticks, gas_ppm, cave_ppm)


class ClairSim(ec.Sim):
    """The planner's information: no hazard is ever hit and no scan is ever needed."""

    def ring(self, first_visit):
        return 0.0, 0.0

    def discovery(self, s):
        return 0.0, 0.0, 0.0

    def final_descent(self, *a, **k):
        fuel, ticks, heat, haz, cargo = super().final_descent(*a, **k)
        return fuel, ticks, heat, 0.0, cargo


class NoHazSim(ec.Sim):
    """Sensitivity: the non-clairvoyant agent pays NO hazard premium at all (no ring hits, no ring or descent
    scans), but still pays fog discovery scans, price learning and the gate premium."""

    def ring(self, first_visit):
        return 0.0, 0.0

    def discovery(self, s):
        blind, scans, stub = super().discovery(s)
        if self.fog and self.scan and scans > 0:
            scans -= 1.0                      # drop the ring scan, keep the locating scans
        elif not self.fog:
            scans = 0.0
        return blind, scans, stub

    def final_descent(self, *a, **k):
        keep = self.scan
        self.scan = False                     # no descent hazard scans
        try:
            fuel, ticks, heat, haz, cargo = super().final_descent(*a, **k)
        finally:
            self.scan = keep
        return fuel, ticks, heat, 0.0, cargo


def best(P, B, X, sim_cls, **kw):
    orig = ec.Sim
    ec.Sim = sim_cls
    try:
        return ec.best_run(P, B, X, **kw)[2]
    finally:
        ec.Sim = orig


def gate_premium(B, X, rng) -> float:
    """recon-dip spend minus clairvoyant spend for this draw (econ_check.gate_insurance logic, same rig)."""
    tank, sp, hull = UPGRADES["tank"][1][0], UPGRADES["drill"][1][0], UPGRADES["hull"][0][0]
    open_leg = ec.path_len(69)
    fresh_core = (118 - 82 + 1 - 2) + ec.DETOUR
    vent_ticks = 4 * dig_ticks(TERRAIN["vent"][1], sp)

    def need(bv, bc, bs, br, rate, haz_hp):
        fuel = open_leg + 12 * bv + fresh_core * (0.6 * bc + 0.4 * bs) + 2 * br
        cells = max(0, ceil((fuel - tank) / FUEL_CELL_FU))
        dmg = vent_ticks * rate + haz_hp
        kits = 0
        while hull + kits * (KIT_HP - CONSUMABLES["repair_kit"][2] * rate) - dmg - 20 <= 0 and kits < 9:
            kits += 1
        return min(cells, 3), min(kits, 3)

    fn = SCANNER[1][2] / 1000
    lam_g = sum(gas_ppm(y, X["gas_mult"]) for y in range(82, 119)) / 1e6 * (fresh_core / 37) * fn
    lam_c = sum(cave_ppm(y, X["cave_mult"]) for y in range(82, 119)) / 1e6 * (fresh_core / 37) * fn
    haz = rng.poisson(lam_g) * X["gas_dmg"] + rng.poisson(lam_c) * X["cave_dmg"]
    exp_haz = lam_g * X["gas_dmg"] + lam_c * X["cave_dmg"]
    cell, kit = CONSUMABLES["fuel_cell"][0], CONSUMABLES["repair_kit"][0]
    c0, k0 = need(B["vent"], B["core"], B["slab"], B["rock"], X["heat_rate"], haz)
    c1, k1 = need(B["vent"], assay_interval(B["core"], *TERRAIN["core"][2], 4)[1], B["slab"], B["rock"],
                  X["heat_rate"], exp_haz + X["gas_dmg"])
    return (c1 * cell + k1 * kit + ec.RECON_COST_CR) - (c0 * cell + k0 * kit)


def main(n: int) -> None:
    rng = np.random.default_rng(20261117)
    with contextlib.redirect_stdout(io.StringIO()):
        ec.fog_discovery(rng)          # fills DISC_SCAN / DISC_BLIND exactly as econ_check does
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(n):
        P, B, X = ec.draw_rules(rng)
        clair = best(P, B, X, ClairSim, fog=False, scan=False, belief="true")
        full_true = best(P, B, X, ec.Sim, fog=False, scan=True, belief="true")
        full_assay = best(P, B, X, ec.Sim, fog=False, scan=True, belief="assay")
        fog_assay = best(P, B, X, ec.Sim, fog=True, scan=True, belief="assay")
        full_nh = best(P, B, X, NoHazSim, fog=False, scan=True, belief="assay")
        fog_nh = best(P, B, X, NoHazSim, fog=True, scan=True, belief="assay")
        gp = gate_premium(B, X, rng)
        rows.append((clair, full_true, full_assay, fog_assay, gp, full_nh, fog_nh))
    a = np.array(rows, dtype=float)
    clair, full_true, full_assay, fog_assay, gp, full_nh, fog_nh = a.T
    ok = clair > 0
    S = clair[ok].sum()
    net = lambda h: (np.maximum(h - gp, 0) * (h > 0))[ok].sum() / S
    f_full, f_fog, z_full, z_fog = net(full_assay), net(fog_assay), net(full_nh), net(fog_nh)
    print("SENSITIVITY TO THE HAZARD PREMIUM (prices from assays, recon gate premium, ratio of sums):")
    print(f"  zero hazard premium (no ring hits, no ring/descent scans): full {z_full:.3f}  fog {z_fog:.3f}")
    for frac in (1 / 3, 1 / 2, 1.0):
        print(f"  hazard premium at {frac:.2f} of the model's (linear interpolation): full {z_full - frac * (z_full - f_full):.3f}"
              f"  fog {z_fog - frac * (z_fog - f_fog):.3f}")
    if z_full > 0.90:
        be = (z_full - 0.90) / (z_full - f_full)
        print(f"  break-even: the full-variant ceiling falls to 0.90 at {be:.2f} of the model's hazard premium")
    print()
    print(f"draws {n}; clairvoyant arrives on {ok.mean():.3f}; clairvoyant Haul mean {clair[ok].mean():.0f}")
    print(f"  hazard information only (full map, scan rings, true prices)      : {full_true[ok].sum() / S:.3f}")
    print(f"  + prices from assays / first sale                                : {full_assay[ok].sum() / S:.3f}")
    print(f"  + gate premium of the spec's recon dip (mean {gp[ok].mean():.0f} cr)            : "
          f"{(np.maximum(full_assay - gp, 0) * (full_assay > 0))[ok].sum() / S:.3f}   <- FULL-variant ceiling (spec model)")
    print(f"  fog, scanning, assays, recon gate premium                        : "
          f"{(np.maximum(fog_assay - gp, 0) * (fog_assay > 0))[ok].sum() / S:.3f}   <- FOG-variant ceiling (spec model)")
    print(f"  fog, max-roll gate insurance instead (+420 cr mean, spec 3.6)     : "
          f"{(np.maximum(fog_assay - 420, 0) * (fog_assay > 0))[ok].sum() / S:.3f}")
    r_fog = np.where(ok, np.maximum(fog_assay - gp, 0) * (fog_assay > 0) / np.where(ok, clair, 1), np.nan)[ok]
    print(f"  per-seed fog ceiling ratio: median {np.median(r_fog):.3f}, p90 {np.percentile(r_fog, 90):.3f},"
          f" share of seeds >= 0.90: {np.mean(r_fog >= 0.90):.2f}")
    print(f"  clairvoyant Haul quantiles p1 {np.percentile(clair[ok], 1):.0f} p5 {np.percentile(clair[ok], 5):.0f}"
          f" p10 {np.percentile(clair[ok], 10):.0f} median {np.median(clair[ok]):.0f} max {clair[ok].max():.0f};"
          f" max/min {clair[ok].max() / max(1, clair[ok].min()):.1f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
