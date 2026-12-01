"""Derivatives of the native function, including its off-anchor quartics."""
import numpy as np
import pytest
from matrix_chem.native_reference import native_reference_from_derivatives


@pytest.mark.parametrize('kind,reference,kwargs,coordinate', [
    ('stretch',1.1,dict(dissociation_energy=.2,library_alpha=1.5),1.4),
    ('angle',1.8,{},1.55),
    ('torsion',.3,dict(periodicity=3),.7),
])
def test_native_four_jet_matches_anchor_and_off_anchor_hessian(kind,reference,kwargs,coordinate):
    derivatives=np.array([.01,.02,.3,-.4,1.2])
    field=native_reference_from_derivatives(kind,reference,derivatives,**kwargs)
    np.testing.assert_allclose(field.derivatives_through_four(reference),derivatives,atol=2e-13)
    jet=field.derivatives_through_four(coordinate)
    np.testing.assert_allclose(jet[:3],field.value_gradient_hessian(coordinate),atol=2e-13)
    h=1e-4
    hp=field.value_gradient_hessian(coordinate+h)[2]
    hm=field.value_gradient_hessian(coordinate-h)[2]
    np.testing.assert_allclose(jet[3],(hp-hm)/(2*h),rtol=3e-6,atol=1e-7)
    np.testing.assert_allclose(jet[4],(hp-2*jet[2]+hm)/h**2,rtol=3e-6,atol=1e-6)
    assert abs(jet[4]-derivatives[4]) > 1e-3


def test_dissociation_branch_and_domain_validation():
    field=native_reference_from_derivatives('stretch',1.,[0.,0.,.4,-.5,1.],dissociation_energy=.2,library_alpha=2.)
    np.testing.assert_array_equal(field.derivatives_through_four(5.),[.2,0.,0.,0.,0.])
    with pytest.raises(ValueError,match='positive'):
        field.derivatives_through_four(0.)
