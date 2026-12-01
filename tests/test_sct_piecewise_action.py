"""Explicit turning-point integration without flattening a supplied path."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.special import log_expit
from matrix_kinetics.advanced_tunneling import SCTPath,sct_log_transmission,kinetic_scale_cm


def make(s,v,allow=False):
    return SCTPath(s,v,np.ones(len(s)),np.zeros(len(s)),np.zeros(len(s)),
        'harmonic_transverse_ground_state','test','curvilinear_surface',allow)


def test_general_turning_point_route_equals_original_single_barrier():
    s=np.linspace(-4.,4.,101);p=make(s,20-s*s)
    q=replace(p,allow_subbarrier_extrema=True)
    for E in [5.,10.,18.,22.]:
        assert sct_log_transmission(p,E)==pytest.approx(sct_log_transmission(q,E),abs=2e-11)


def test_every_forbidden_segment_is_integrated_without_changing_the_potential():
    s=np.linspace(-3.,3.,401);v=20*np.exp(-((s+.8)/.5)**2)+14*np.exp(-((s-.8)/.4)**2)
    with pytest.raises(ValueError,match='monotone'):
        make(s,v)
    p=make(s,v,True);E=8.;potential=PchipInterpolator(s,v)
    roots=potential.solve(E,extrapolate=False)
    assert len(roots)==4
    action=sum(quad(lambda x:np.sqrt(max(0.,2*(potential(x)-E)/kinetic_scale_cm())),a,b,
        points=s[(s>a)&(s<b)],epsabs=1e-10,limit=800)[0] for a,b in [(roots[0],roots[1]),(roots[2],roots[3])])
    assert sct_log_transmission(p,E)==pytest.approx(log_expit(-2*action),abs=2e-10)
    np.testing.assert_array_equal(p.adiabatic_potential_cm,v)
