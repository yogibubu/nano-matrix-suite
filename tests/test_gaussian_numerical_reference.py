import numpy as np
import pytest
from matrix_gaussian.numerical_reference import rebase_axis_second_derivatives


def test_independent_quadratic_stencils_keep_the_displaced_values():
    rng=np.random.default_rng(93);first=rng.normal(size=(3,4));second=rng.normal(size=(3,4))
    origin=rng.normal(size=4);wrong=origin+np.array([.1,-.2,.03,.04]);steps=np.array([.02,.04,.03])
    plus=origin+steps[:,None]*first+.5*steps[:,None]**2*second
    minus=origin-steps[:,None]*first+.5*steps[:,None]**2*second
    saved=np.stack(((plus-minus)/(2*steps[:,None]),(plus+minus-2*wrong)/steps[:,None]**2))
    corrected,report=rebase_axis_second_derivatives(saved,wrong,origin,steps)
    np.testing.assert_array_equal(corrected[0],saved[0])
    np.testing.assert_allclose(corrected[0],first,atol=1e-13)
    np.testing.assert_allclose(corrected[1],second,atol=2e-12)
    reconstructed_plus=origin+steps[:,None]*corrected[0]+.5*steps[:,None]**2*corrected[1]
    np.testing.assert_allclose(reconstructed_plus,plus,atol=1e-15)
    assert report['first_derivatives_unchanged']


def test_nonpositive_steps_are_rejected():
    with pytest.raises(ValueError):
        rebase_axis_second_derivatives(np.zeros((2,2,3)),np.zeros(3),np.zeros(3),[.1,0])


def test_origin_free_stencil_is_independent_of_an_arbitrary_constant():
    from matrix_gaussian.numerical_reference import origin_free_second_derivative
    step=.02;linear=np.array([.3,-.2]);quadratic=np.array([2.,-3.]);cubic=np.array([.4,.9])
    def sample(x):return np.array([7.,-4.])+linear*x+quadratic*x*x/2+cubic*x**3/6
    values=[sample(m*step) for m in (-2,-1,1,2)]
    got=origin_free_second_derivative(*values,step)
    np.testing.assert_allclose(got,quadratic,atol=2e-12)
    np.testing.assert_allclose(origin_free_second_derivative(*(v+2. for v in values),step),quadratic,atol=2e-12)


def test_origin_free_stencil_has_the_declared_quartic_error():
    from matrix_gaussian.numerical_reference import origin_free_second_derivative
    step=.03;fourth=np.array([3.,-2.])
    got=origin_free_second_derivative(*(fourth*(m*step)**4/24 for m in (-2,-1,1,2)),step)
    np.testing.assert_allclose(got,5*step**2*fourth/12,atol=1e-16)
