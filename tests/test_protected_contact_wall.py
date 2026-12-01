import numpy as np
import pytest
from matrix_architect.positive_completion import ProtectedContactWall


def test_wall_preserves_retained_jets_and_has_exact_outer_support():
    wall=ProtectedContactWall([[0.,0.],[1.,1.]],.2,.003,2.03,2.06)
    # Fourth-order angular zeros preserve values and first/second derivatives.
    radii=np.array([2.,2.01]);z=np.array([[0.,0.],[1.,1.]])
    np.testing.assert_array_equal(wall.energy_values(z,radii),0.)
    for step in (1e-3,5e-4):
        plus=wall.energy_values(z+[step,0.],radii)
        minus=wall.energy_values(z-[step,0.],radii)
        np.testing.assert_allclose((plus-minus)/(2*step),0.,atol=1e-11)
        assert np.max((plus+minus)/step**2)<1e-4
    np.testing.assert_array_equal(wall.energy_values(np.ones((3,2))*.4,[2.06,2.07,10.]),0.)
    q=np.random.default_rng(71).normal(size=(50,2));r=np.full(50,2.02)
    e=wall.energy_values(q,r)
    assert np.all(e>=0) and np.all(e<=wall.coefficient)
    np.testing.assert_array_equal(ProtectedContactWall.from_dict(wall.to_dict()).energy_values(q,r),e)


def test_wall_has_flat_radial_boundary_and_rejects_negative_coefficients():
    wall=ProtectedContactWall([[0.]],.2,.003,2.03,2.06)
    # The C4 taper starts with a fifth-order departure at either endpoint.
    for h in (1e-4,5e-5):
        value=wall.energy_values([[1.]],np.array([2.06-h]))[0]
        assert abs(value)<1e-10
    with pytest.raises(ValueError):ProtectedContactWall([[0.]],.2,-.01,2.03,2.06)
