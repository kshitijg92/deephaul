"""Reproduce the horizontal Markov surrogate fit from public initial observations."""
import numpy as np

from deephaul.core.engine import make_config, observe, reset
from deephaul.core.constants import BAND_MIX, DEFAULT, TERRAIN_GLYPHS


def fit():
    equal = pairs = independent = 0
    for seed in range(64):
        obs = observe(reset(seed, make_config(variant="full")))
        rows = np.array([list(s) for s in obs["known_terrain"]])
        for (_, lo, hi), mix in zip(DEFAULT.bands, BAND_MIX):
            band = rows[lo:hi+1]
            valid = np.isin(band, [TERRAIN_GLYPHS[t] for t, _ in mix])
            for keel in DEFAULT.keel_rows:
                for y in keel:
                    if lo <= y <= hi:
                        valid[y-lo] = False
            mask = valid[:, 1:] & valid[:, :-1]
            pairs += mask.sum()
            equal += ((band[:, 1:] == band[:, :-1]) & mask).sum()
            independent += mask.sum() * sum((w/1000)**2 for _, w in mix)
    return int(equal), int(pairs), float(independent), (equal-independent)/(pairs-independent)


if __name__ == "__main__":
    print(fit())
