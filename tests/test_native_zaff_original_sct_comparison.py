"""Regression for the matched PES/ZAFF comparison, without PES acquisition."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from compare_native_zaff_original_sct import OriginalBondSurface,path_probability,D,xyz


class QuadraticBondPES:
    def __init__(self):self.H=np.array([[.5,.1],[.1,.8]])
    def jet1(self,q):return .5*np.asarray(q)@self.H@q,self.H@q
    def __call__(self,q):return self.jet1(q)[0]
    def hessian(self,q):return self.H


def test_restricted_bond_lift_preserves_energy_gradient_and_hessian():
    pes=QuadraticBondPES();adapter=OriginalBondSurface(pes);q=np.array([1.7,2.3]);v=adapter(xyz(q))
    assert v.energy_hartree==pytest.approx(pes(q))
    np.testing.assert_allclose(D.T@v.gradient_hartree_per_bohr,pes.jet1(q)[1],atol=1e-15)
    np.testing.assert_allclose(D.T@v.hessian_hartree_per_bohr2@D,pes.H,atol=1e-15)
    assert adapter.energy(xyz(q))==pytest.approx(pes(q))


def paths(curvature):
    s=np.linspace(-1.,1.,41);V=1000*(1-s*s);w=np.full(41,1500.)
    zct,_,_=path_probability(s,V,w,np.full(41,curvature),'zct',points=101)
    sct,_,_=path_probability(s,V,w,np.full(41,curvature),'sct',points=101)
    return zct,sct


def test_zero_curvature_sct_and_zct_are_identical():
    a,b=paths(0.)
    np.testing.assert_array_equal([a(x) for x in [100.,400.,900.,1000.,1300.]],
                                  [b(x) for x in [100.,400.,900.,1000.,1300.]])


def test_curvature_changes_action_without_changing_potential():
    a,b=paths(.5)
    for E in [100.,400.,900.]:assert b(E)>a(E)
    assert b(1000.)==pytest.approx(-np.log(2.))


def test_reflected_continuation_and_closed_endpoint():
    a,b=paths(.5)
    assert b(0.)==-np.inf
    assert np.exp(b(800.))+np.exp(b(1200.))==pytest.approx(1.)
    assert b(2200.)==0.
