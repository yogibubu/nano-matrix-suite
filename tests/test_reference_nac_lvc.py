import numpy as np
import pytest
from matrix_trinity.reference_nac_lvc import reference_nac_lvc


def convert(w,c=.02,m=.015,j=None,**extra):
    if j is None:j=np.array([[.4,.1],[.2,-.3],[0.,.2]])
    kwargs=dict(electronic_state_labels=['Lb','La'],coordinate_basis_id='frozen-q',
                source_convention='bra_i_dH_CAS_ket_j_Eh_per_bohr')
    kwargs.update(extra)
    return reference_nac_lvc(w,c,m,j,**kwargs)


def test_cas_denominator_and_mc_gap_are_distinct_physical_roles():
    w=np.array([[.002,-.004,.003]])
    j=np.array([[.4,.1],[.2,-.3],[0.,.2]])
    a=convert(w,j=j)
    np.testing.assert_allclose(a['reference_nac_per_bohr'],[[.1,-.2,.15]])
    # A cancelling dot product can leave floating-point roundoff at zero.
    # Bound only arithmetic error; the physical reference and NAC stay fixed.
    arithmetic_bound=8*np.finfo(float).eps*float(np.max(np.abs(w/.02)@np.abs(j)))
    np.testing.assert_allclose(a['normal_derivative_couplings'],[0.,.1],atol=arithmetic_bound)
    np.testing.assert_allclose(a['linear_vibronic_couplings_hartree'],[0.,.0015],atol=1e-18)
    b=convert(w,c=.02,m=.02)
    np.testing.assert_allclose(b['linear_vibronic_couplings_hartree'],
        b['energy_weighted_reference_normal_hartree'],atol=.02*arithmetic_bound)


def test_electronic_order_preserves_signed_gap_and_reference_nac_antisymmetry():
    w=np.array([[.002,-.004,.003]]);a=convert(w);b=convert(w,c=-.02,m=-.015)
    np.testing.assert_allclose(b['reference_nac_per_bohr'],-a['reference_nac_per_bohr'])
    np.testing.assert_allclose(b['linear_vibronic_couplings_hartree'],a['linear_vibronic_couplings_hartree'])


def test_spatial_and_normal_coordinate_covariance():
    w=np.array([[.002,-.004,.003]]);j=np.array([[.4,.1],[.2,-.3],[0.,.2]])
    a=convert(w,j=j);r=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
    b=convert(w@r,j=r.T@j)
    np.testing.assert_allclose(a['linear_vibronic_couplings_hartree'],b['linear_vibronic_couplings_hartree'],atol=1e-18)
    s=np.array([[0.,1.],[-1.,0.]])
    b=convert(w,j=j@s)
    np.testing.assert_allclose(b['linear_vibronic_couplings_hartree'],a['linear_vibronic_couplings_hartree']@s,atol=1e-18)


def test_missing_unit_convention_and_degenerate_reference_fail():
    w=np.ones((1,3))
    with pytest.raises(ValueError,match='convention'):convert(w,source_convention='unspecified GDV output')
    with pytest.raises(ValueError,match='nondegenerate'):convert(w,c=0.)
    with pytest.raises(ValueError,match='map'):convert(w,j=np.eye(2))
