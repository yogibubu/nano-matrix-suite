from math import factorial
from itertools import permutations

import numpy as np
import pytest

from matrix_rovib.isotopic_cubic import isotopic_masses_amu
from matrix_rovib.vibin import modes_from_hessian
from matrix_trinity.rectilinear_rovibrational import rectilinear_alpha_constants, contract_hybrid_deltavib
from matrix_trinity.sonic_rovibrational import (
    rovibrational_constants_from_modal_derivatives, _ROTATIONAL_METRIC_CM, _CM_PER_MHZ,
)
from matrix_gf.harmonic import CM_PER_HARTREE


def sample(saddle=False):
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[-.2,.9,0.]])
    masses=isotopic_masses_amu(['O','H','H'])
    _,modes=modes_from_hessian(masses,np.eye(9)[np.tril_indices(9)],xyz)
    w=np.array([-800. if saddle else 800.,1300.,1700.])
    rng=np.random.default_rng(18);f3=rng.normal(size=(3,)*3)*1e-4
    f3=sum(f3.transpose(p) for p in permutations(range(3)))/factorial(3)
    return xyz,masses,modes,w,f3


def test_stable_alpha_matches_existing_full_metric_contraction():
    xyz,masses,modes,w,f3=sample()
    result=rectilinear_alpha_constants(xyz,masses,modes,w,f3)
    scale=np.sqrt(_ROTATIONAL_METRIC_CM/w)
    reduced=f3*CM_PER_HARTREE*np.einsum('i,j,k->ijk',scale,scale,scale)
    reference=rovibrational_constants_from_modal_derivatives(
        w,reduced,np.zeros_like(f3),result.metric_zero_cm,result.metric_first_cm,
        result.metric_second_diagonal_cm)
    np.testing.assert_allclose(result.alpha_mhz,reference.alpha_cm/_CM_PER_MHZ,rtol=1e-11,atol=1e-10)


def test_signed_field_is_preserved_and_observable_selection_is_explicit():
    xyz,masses,modes,w,f3=sample(True);original=f3.copy()
    result=rectilinear_alpha_constants(xyz,masses,modes,w,f3)
    assert np.max(abs(result.alpha_mhz[0].imag))>0
    np.testing.assert_allclose(result.alpha_mhz[1:].imag,0,atol=1e-10)
    with pytest.raises(ValueError,match='complex'):
        contract_hybrid_deltavib(result.alpha_mhz,omitted_diagonal_modes=(),additive_dvr_mhz=np.zeros(3))
    output=contract_hybrid_deltavib(result.alpha_mhz,omitted_diagonal_modes=(0,),additive_dvr_mhz=[1.,2.,3.])
    np.testing.assert_allclose(output['delta_vib_mhz'],-.5*result.alpha_mhz[1:].real.sum(axis=0)+[1,2,3])
    np.testing.assert_array_equal(f3,original)
    phases=np.array([-1.,1.,-1.])
    alternate=rectilinear_alpha_constants(xyz,masses,modes*phases[:,None,None],w,
                                         f3*np.einsum('i,j,k->ijk',phases,phases,phases))
    np.testing.assert_allclose(alternate.alpha_mhz,result.alpha_mhz,rtol=1e-11,atol=1e-10)
