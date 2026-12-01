"""Coordinate consistency and explicit reduced-interaction saddle benchmarks."""
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from matrix_trinity.transition_state import (
    TransitionStateField, solve_transition_state_normal_form,
    transition_state_channel_matrix,
)

_path = (Path(__file__).resolve().parents[1] / 'docs/reports/'
         'curvilinear_sctst_validation_20261024/validate.py')
_spec = importlib.util.spec_from_file_location('sctst_validation_models', _path)
models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(models)


@pytest.mark.parametrize('lam', [50., 100., 400.])
@pytest.mark.parametrize('frequencies,bends', [
    ((500.,), (.12,)), ((500., 900.), (.12, -.08)),
    ((400., 800., 1100.), (.12, .06, -.04)),
])
def test_full_saddle_coordinate_equivalence(lam, frequencies, bends):
    kwargs = dict(lam=lam, frequencies=frequencies, bends=bends)
    rect = models.solve(**kwargs)
    curv = models.solve(**kwargs, chart='curvilinear')
    basis = list(product(range(3), repeat=len(frequencies)))
    for action in (-.7, 0., .7):
        np.testing.assert_allclose(transition_state_channel_matrix(rect, action, basis),
                                   transition_state_channel_matrix(curv, action, basis),
                                   rtol=0, atol=2e-10)


@pytest.mark.parametrize('b', [-.12, -.03, .03, .12])
def test_nonconstant_jacobian_requires_quantum_pseudopotential(b):
    # x=u+b*u**2, half-density wavefunction phi=sqrt(dx/du)*psi.
    # G=lambda/(1+2*b*u)**2, U(0)=-5*lambda*b**2/2.
    # Including U must leave the inverted harmonic oscillator unchanged to QNF4.
    lam = 100.
    args = ([-lam], np.full((1,) * 3, -6 * lam * b),
            np.full((1,) * 4, -12 * lam * b*b),
            np.full((1,) * 3, -4 * lam * b), np.full((1,) * 4, 24 * lam * b*b))
    correct = solve_transition_state_normal_form(TransitionStateField(
        *args, constant_shift_cm=-2.5 * lam * b*b))
    wrong = solve_transition_state_normal_form(TransitionStateField(*args))
    for action in (-.8, 0., .6):
        actual = transition_state_channel_matrix(correct, action, np.empty((1, 0), int))[0, 0]
        omitted = transition_state_channel_matrix(wrong, action, np.empty((1, 0), int))[0, 0]
        assert actual == pytest.approx(lam * action, abs=2e-12)
        assert omitted - actual == pytest.approx(2.5 * lam * b*b, abs=2e-12)


def test_flattened_potential_does_not_justify_deleting_metric():
    correct = models.solve(frequencies=(500.,), bends=(.12,), chart='curvilinear')
    wrong = models.solve(frequencies=(500.,), bends=(.12,), chart='curvilinear', omit_metric=True)
    assert max(abs(models.coefficients(correct, (0,)) - models.coefficients(wrong, (0,)))) > .1


@pytest.mark.parametrize('residual', [-20., -5., 5., 20.])
def test_coordinate_equivalence_with_genuine_residual_potential_coupling(residual):
    rect = models.solve(residual_cubic=residual)
    curv = models.solve(residual_cubic=residual, chart='curvilinear')
    basis = list(product(range(3), repeat=2))
    for I in (-.7, 0., .7):
        np.testing.assert_allclose(transition_state_channel_matrix(rect, I, basis),
            transition_state_channel_matrix(curv, I, basis), rtol=0, atol=2e-10)


@pytest.mark.parametrize('lam', [50., 100.])
@pytest.mark.parametrize('count', [0, 1, 2])
def test_reduced_curvilinear_interactions_in_adiabatic_regime(lam, count):
    kwargs = dict(lam=lam, frequencies=(500., 900., 1300.), bends=(.12, .08, .05))
    full = models.solve(**kwargs)
    rect = models.solve(**kwargs, active=tuple(range(count)))
    curv = models.solve(**kwargs, chart='curvilinear', active=tuple(range(count)))
    energies = 4350. + np.linspace(-70., 70., 15)
    p0 = models.probability_curve(full, [(0, 0, 0)], energies)
    er = max(abs(models.probability_curve(rect, [(0, 0, 0)], energies) - p0))
    ec = max(abs(models.probability_curve(curv, [(0, 0, 0)], energies) - p0))
    assert ec < er / 3
    bath = [occ for occ in product(range(4), repeat=3) if sum(occ) <= 3]
    for T in (100., 300., 600.):
        f0 = models.channel_flux(full, bath, T)
        assert abs(models.channel_flux(curv, bath, T) / f0 - 1) < abs(
            models.channel_flux(rect, bath, T) / f0 - 1)


def test_no_universal_curvilinear_superiority_outside_adiabatic_regime():
    kwargs = dict(lam=1200., frequencies=(500., 900., 1300.), bends=(.12, .08, .05))
    full = models.solve(**kwargs)
    energies = 4350. + np.linspace(-70., 70., 29)
    reference = models.probability_curve(full, [(0, 0, 0)], energies)
    errors = [max(abs(models.probability_curve(models.solve(**kwargs, chart=chart, active=()),
                    [(0, 0, 0)], energies) - reference))
              for chart in ('rectilinear', 'curvilinear')]
    assert errors[1] > errors[0]


@pytest.mark.parametrize('chart', ['rectilinear', 'curvilinear'])
def test_reaction_mode_permutation_and_channel_spectrum(chart):
    field = models.valley(chart=chart)
    permutation = [2, 0, 1]
    def permute(tensor):
        return tensor[np.ix_(*([permutation] * tensor.ndim))]
    changed = TransitionStateField(field.signed_frequencies_cm[permutation],
        permute(field.cubic_cm), permute(field.quartic_cm),
        permute(field.metric_first_cm), permute(field.metric_second_cm),
        barrier_energy_cm=field.barrier_energy_cm)
    first = solve_transition_state_normal_form(field)
    second = solve_transition_state_normal_form(changed)
    basis = np.array(list(product(range(3), repeat=2)))
    for I in (-.7, 0., .7):
        np.testing.assert_allclose(transition_state_channel_matrix(first, I, basis),
            transition_state_channel_matrix(second, I, basis[:, ::-1]), rtol=0, atol=1e-10)


@pytest.mark.parametrize('bend', [.12, .06, .03])
def test_independent_complex_scaled_second_order_quantum_reference(bend):
    nf = models.solve(frequencies=(500.,), bends=(bend,))
    for nb in (0, 1):
        A, B, C = models.coefficients(nf, (nb,)); I = -.5j
        _exact, pt = models.independent_complex_reference(100., 500., bend, 12, nb)
        assert A + B * I + C * I**2 == pytest.approx(pt, abs=2e-9)


def test_both_metric_and_potential_transform_classical_energy():
    lam = 100.; frequencies = np.array([500., 900.]); a = np.array([.12, -.08])
    rng = np.random.default_rng(20261024)
    for _ in range(30):
        u = rng.normal(size=3); p = rng.normal(size=3)
        # Canonical momenta p_x=P_u-2*x*a.P_v, p_y=P_v.
        y = u[1:] + a * u[0]**2
        cart_p = np.r_[p[0] - 2*u[0]*np.dot(a, p[1:]), p[1:]]
        cart = .5*np.dot([lam, *frequencies], cart_p**2) - .5*lam*u[0]**2
        cart += .5*np.dot(frequencies, (y - a*u[0]**2)**2)
        G = np.diag([lam, *frequencies])
        G[0, 1:] = G[1:, 0] = -2*lam*a*u[0]
        G[1:, 1:] += 4*lam*np.outer(a, a)*u[0]**2
        internal = .5*p@G@p - .5*lam*u[0]**2 + .5*np.dot(frequencies, u[1:]**2)
        assert internal == pytest.approx(cart, rel=2e-14, abs=2e-11)


def test_covariant_path_modes_are_not_curved_dividing_surface_modes():
    # Distinguish both declared SCT mode definitions on a nonstationary path.
    # x=u+b*v**2,y=v; V=F*x-k*x**2/2+omega*y**2/2 at the origin.
    # Curved surface u=constant: V_vv=omega+2*b*F.
    # Levi-Civita Hessian subtracts Gamma^u_vv*V_u and gives omega.
    from matrix_gf.tunneling_path import internal_path_geometry
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
    force, omega, b = 2e-4, 5e-4, .3
    dg = np.zeros((2, 2, 2))
    dg[0, 1, 1] = dg[1, 0, 1] = -2*b
    hessian = np.diag([-1e-4, omega + 2*b*force])
    geometry = internal_path_geometry([force, 0.], hessian, np.eye(2), dg,
                                     transverse_mode_definition='covariant')
    curved = internal_path_geometry([force, 0.], hessian, np.eye(2), dg)
    covariant = np.sqrt(omega) * HESSIAN_EIGENVALUE_TO_CM
    surface = np.sqrt(omega + 2*b*force) * HESSIAN_EIGENVALUE_TO_CM
    assert geometry.frequencies_cm[0] == pytest.approx(covariant, rel=1e-13)
    assert surface / geometry.frequencies_cm[0] - 1 > .1
    assert curved.frequencies_cm[0] == pytest.approx(surface, rel=1e-13)
    np.testing.assert_allclose(curved.curvature, geometry.curvature, atol=1e-15)


@pytest.mark.parametrize('chart', ['rectilinear', 'curvilinear'])
def test_native_wilson_adapter_with_nondiagonal_metric(chart):
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
    field = models.valley(frequencies=(500.,), bends=(.12,), chart=chart)
    # Native displacements s=D*q; dense D prevents an identity-metric shortcut.
    D = np.array([[1.2, .1], [.2, .9]]); inverse = np.linalg.inv(D)
    kinetic_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    f2 = inverse.T @ np.diag(field.signed_frequencies_cm) @ inverse / CM_PER_HARTREE
    f3 = np.einsum('abc,ai,bj,ck->ijk', field.cubic_cm, inverse, inverse, inverse) / CM_PER_HARTREE
    f4 = np.einsum('abcd,ai,bj,ck,dl->ijkl', field.quartic_cm,
                   inverse, inverse, inverse, inverse) / CM_PER_HARTREE
    G = D @ np.diag(abs(field.signed_frequencies_cm)) @ D.T / kinetic_scale
    g1 = np.einsum('ia,jb,abc,ck->ijk', D, D, field.metric_first_cm, inverse) / kinetic_scale
    g2 = np.einsum('ia,jb,abcd,ck,dl->ijkl', D, D, field.metric_second_cm,
                   inverse, inverse) / kinetic_scale
    source = SonicVPT2Input(f2, f3, f4, G, g1, g2, 0., 'complete')
    converted = TransitionStateField.from_trinity(source, barrier_energy_cm=3000.)
    direct = solve_transition_state_normal_form(field)
    native = solve_transition_state_normal_form(converted)
    for I in (-.7, 0., .7):
        np.testing.assert_allclose(transition_state_channel_matrix(direct, I, [[0], [1], [2]]),
            transition_state_channel_matrix(native, I, [[0], [1], [2]]), rtol=0, atol=2e-10)
