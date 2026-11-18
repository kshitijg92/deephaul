"""Ordinary-domain OC2 parity panel. Frozen generator with the b_d_parity parameters."""
from fractions import Fraction

import numpy as np

from deephaul.killtest import killtest as k


def test_frozen_oc2_parity_panel():
    # The upstream test_simulator_matches_reference fixture uses two trials and seed 109.
    rng = np.random.default_rng(109)
    shape = (2,192)
    sigma = np.sqrt(np.log1p(.4**2))
    reference = 5000*rng.lognormal(-.5*sigma**2,sigma,shape)
    low = rng.random(shape)<.30
    reference *= np.where(low,.04,1.)
    common = rng.random((*shape,1,1))
    uniforms = np.where(rng.random((*shape,2,3))<.7,common,rng.random((*shape,2,3)))
    failures = (uniforms<.15/.30) & low[:,:,None,None]
    z = (np.sqrt(.45)*rng.normal(size=(*shape,1,1)) + np.sqrt(.20)*rng.normal(size=(*shape,2,1))
         + np.sqrt(.35)*rng.normal(size=(*shape,2,3)))
    q = .80/(1-.15*.04/.712)
    quality = q+.4*(1-q)*np.tanh(z)
    hauls = (.90*reference)[:,:,None,None]*quality*~failures
    for trial in range(2):
        ref = reference[trial]
        frp = np.repeat((.95*(.90*ref))[:,None],2,axis=1)
        script = hauls[trial,:,:,0]
        for n in (96,192):
            idx = np.random.default_rng(0).integers(0,n,(10000,n))
            numerator = script[idx].sum(1)
            out = k.clause1_look(script[:n],ref[:n],frp[:n],upper_bound=1.01*ref[:n],bounds_validated=True)
            for key,den in (("L",ref),("U",frp),("G",1.01*ref)):
                sums = den[idx].sum(1).reshape(10000,-1)
                expected = np.percentile(numerator/sums,(1.25,98.75),axis=0)
                np.testing.assert_allclose(np.array(out.diagnostics[key+"_ci"],dtype=float),expected,rtol=1e-13)
            assert out.state=="FALSE"
        expert = script[:26,1]
        models = hauls[trial,:26,1,1:]
        rand = .02*ref[:26]
        out = k.clause2(expert,models,ref[:26],rand,invalid_outputs=[0,0],outputs=[26,26])
        idx = np.random.default_rng(0).integers(0,26,(10000,26))
        diff = (expert[:,None]-models)/(ref[:26]-rand)[:,None]
        lo,hi = np.percentile(diff[idx].mean(1),(5,97.5),axis=0)
        np.testing.assert_allclose(np.array(out.diagnostics["lower95"],dtype=float),lo)
        np.testing.assert_allclose(np.array(out.diagnostics["upper97_5"],dtype=float),hi)
        assert out.state == ("TRUE" if min(lo)>Fraction(1,40) else "FALSE" if min(hi)<Fraction(1,40) else "power-limited")
