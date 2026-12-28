import numpy as np

from matrix_architect.torsion_pair_selection import (
    select_reference_anchored_torsion_pair,torsion_pair_response)
from matrix_zaff.bonded import BondOrderDampedTorsionPairPotential, CompactPlateauRadialFactor


def test_asymmetric_pair_is_selected_without_control_data():
    phase=np.vstack(([0.,0.],np.random.default_rng(7).uniform(-2.5,2.5,(17,2))))
    a,b=phase.T
    e=.003*(np.cos(a)-1)+.002*np.sin(2*b)+.001*(np.cos(a)-1)*np.sin(2*b)
    g=np.c_[-.003*np.sin(a)-.001*np.sin(a)*np.sin(2*b),
             .004*np.cos(2*b)+.002*(np.cos(a)-1)*np.cos(2*b)]
    result=select_reference_anchored_torsion_pair(phase,e,np.zeros(len(e)),g,np.zeros_like(g),
        harmonic_sets=((1,),(2,),(1,2)),regularizations=(0.,))
    assert result['selected']['axes']==((1,),(2,))
    assert result['selected']['pair']==(1,2)
    assert result['selected']['cv_mse']<1.e-24
    probe=np.array([[.4,-.7],[.4+2*np.pi,-.7]])
    value=torsion_pair_response(probe,[0,0],((1,),(2,)),(1,2))@result['coefficients_hartree']
    np.testing.assert_allclose(value[0],value[1],atol=1.e-14)


def test_supported_pair_internal_gradient_hessian_and_dissociation():
    support=CompactPlateauRadialFactor(1.4,2.,3.)
    potential=BondOrderDampedTorsionPairPotential((support,support),(1,2),(.3,-.4),('cos','sin'),.003)
    q=np.array([2.2,1.5,1.1,-.8]);value=potential.derivatives(*q)
    h=1.e-5
    for j in range(4):
        d=np.zeros(4);d[j]=h
        vp=potential.derivatives(*(q+d));vm=potential.derivatives(*(q-d))
        np.testing.assert_allclose((vp.energy-vm.energy)/(2*h),value.gradient[j],rtol=1.e-7,atol=1.e-10)
        np.testing.assert_allclose((vp.gradient-vm.gradient)/(2*h),value.hessian[:,j],rtol=1.e-7,atol=1.e-10)
    zero=potential.derivatives(3.1,1.5,1.1,-.8)
    assert zero.energy==0.
    np.testing.assert_array_equal(zero.gradient,0.)
    np.testing.assert_array_equal(zero.hessian,0.)
