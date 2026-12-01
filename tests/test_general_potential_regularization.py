"""General shared regularizers: jet preservation, derivatives, remote stability."""
import numpy as np
import pytest
from matrix_gf import RegularizedQuarticPotential, handy_gaussian_derivative_potential, handy_morse_derivative_potential
from matrix_kinetics.transverse_regularization import regularized_mode_levels


@pytest.mark.parametrize('power',[1,2,3])
def test_multidimensional_analytic_gradient_hessian(power):
    h=np.array([[2.,.2],[.2,3.]])
    c=np.full((2,)*3,-.3);q=np.full((2,)*4,-.2)
    model=RegularizedQuarticPotential(h,c,q,1.4,metric=np.array([[1.,.1],[.1,2.]]),damping_power=power,wall_strength=.05,constant=3.,linear=[.1,-.2])
    point=np.array([.4,-.6]);step=2e-5
    energy,g,H=model.energy_gradient_hessian(point)
    assert np.isfinite(energy)
    numerical_g=np.array([(model.energy(point+e)-model.energy(point-e))/(2*step) for e in np.eye(2)*step])
    numerical_h=np.column_stack([(model.energy_gradient_hessian(point+e)[1]-model.energy_gradient_hessian(point-e)[1])/(2*step) for e in np.eye(2)*step])
    np.testing.assert_allclose(g,numerical_g,atol=2e-8)
    np.testing.assert_allclose(H,numerical_h,atol=2e-7)


@pytest.mark.parametrize('power',[1,3])
def test_local_quartic_jet_is_preserved(power):
    model=RegularizedQuarticPotential(np.array([[100.]]),np.full((1,)*3,12.),np.full((1,)*4,-24.),2.,damping_power=power)
    x=np.linspace(-.015,.015,21)
    coef=np.polynomial.polynomial.polyfit(x,[model.energy([v]) for v in x],8)
    np.testing.assert_allclose(coef[:5],[0.,0.,50.,2.,-1.],atol=3e-6)
    assert model.metadata()['local_derivatives_preserved_through']==4
    assert model.energy([100.])>1e5


def test_handy_gaussian_has_original_F2_F4_and_no_descending_quartic_tail():
    x=np.linspace(-.02,.02,31)
    potential,_=handy_gaussian_derivative_potential(x,100.,-24.,.04)
    coef=np.polynomial.polynomial.polyfit(x,potential,8)
    np.testing.assert_allclose(coef[:5],[0.,0.,50.,0.,-1.],atol=2e-6)
    values,_=handy_gaussian_derivative_potential(np.linspace(0.,20.,1000),100.,-24.,.04)
    assert np.all(np.diff(values)>=-1e-10)


def test_handy_morse_preserves_general_jet():
    x=np.linspace(-.01,.01,31)
    potential,_=handy_morse_derivative_potential(x,100.,-30.,7.)
    coef=np.polynomial.polynomial.polyfit(x,potential,8)
    np.testing.assert_allclose(coef[:5],[0.,0.,50.,-5.,7/24],atol=3e-5)


def test_regularized_high_levels_grid_convergence_and_anchor():
    controls=dict(max_quanta=12,model='handy-gaussian',beta=.04,
                  wall_scale=6.,wall_height_cm=10000.,fundamental_anchor_cm=98.)
    a=regularized_mode_levels(100.,0.,-24.,grid_points=180,half_width=8.,**controls)
    b=regularized_mode_levels(100.,0.,-24.,grid_points=240,half_width=9.,**controls)
    np.testing.assert_allclose(a['excitation_levels_cm'],b['excitation_levels_cm'],atol=1e-5)
    assert b['excitation_levels_cm'][1]==pytest.approx(98.)
    assert np.all(np.diff(b['excitation_levels_cm'])>0)
    assert max(b['outer_box_probability'])<1e-7
    assert not b['perturbative_absolute_ZPE_replaced']


@pytest.mark.parametrize('kwargs',[dict(radius=-1),dict(radius=1,damping_power=0),dict(radius=1,wall_degree=4),dict(radius=1,metric=[[-1.]])])
def test_invalid_general_regularizer(kwargs):
    with pytest.raises(ValueError):RegularizedQuarticPotential([[1.]],np.zeros((1,)*3),np.zeros((1,)*4),**kwargs)
