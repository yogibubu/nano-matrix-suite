"""Selected H0 blocks and variational native contact-energy checks."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigh

from matrix_gfn2.pair_contact import PairHamiltonianScale, native_pair_contact_scf
from matrix_gfn2.scc import electronic_entropy_energy, spin_fermi_occupations


def test_only_selected_unlike_atomic_blocks_change():
    h = np.arange(25, dtype=float).reshape(5, 5)
    h = (h+h.T)*.5
    assignment = np.array([0, 0, 1, 2, 3])
    numbers = np.array([47, 7, 6, 47])
    change = PairHamiltonianScale(47, 7, 1.1).correction(h, numbers, assignment)
    active = np.zeros_like(h, dtype=bool)
    active[[0, 1, 4], 2] = True
    active[2, [0, 1, 4]] = True
    np.testing.assert_array_equal(change[~active], np.zeros(np.count_nonzero(~active)))
    np.testing.assert_allclose(change[active], .1*h[active], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(change, change.T)
    np.testing.assert_array_equal(PairHamiltonianScale(47, 7).correction(h, numbers, assignment), np.zeros_like(h))


def test_energy_derivative_is_the_selected_pair_fock():
    h = np.array([[-.7, -.1], [-.1, -.4]])
    dh = PairHamiltonianScale(47, 7, 1.2).correction(h, [47, 7], [0, 1])
    density = np.array([[.9, .2], [.2, .1]])
    direction = np.array([[.3, -.2], [-.2, -.3]])
    step = 1e-5
    numerical = (np.sum((density+step*direction)*dh)-np.sum((density-step*direction)*dh))/(2*step)
    assert numerical == pytest.approx(np.sum(direction*dh), abs=1e-12)


@pytest.mark.parametrize('temperature', [300., 10000.])
def test_pair_contact_matches_independent_thermal_spectral_solution(temperature):
    h = np.array([[-.2, -.03], [-.03, .15]])
    e, c = eigh(h);occ, _ = spin_fermi_occupations(e, 2, temperature_kelvin=temperature)
    state = SimpleNamespace(atomic_numbers=np.array([47, 7]), ao_atom=np.array([0, 1]),
        coordinates_bohr=np.array([[0., 0., 0.], [4., 0., 0.]]), overlap=np.eye(2),
        coefficients=c, alpha_occupations=occ, beta_occupations=np.zeros(2),
        electron_count=1, multiplicity=2)
    reference = SimpleNamespace(orbital_state=state, converged=True,
        energy_hartree=float(np.sum(e*occ))+2.+electronic_entropy_energy(occ, np.zeros(2), temperature))
    calc = SimpleNamespace(temperature_kelvin=temperature,
        _active_native_context=SimpleNamespace(scf_state_fock=lambda p: (h, float(np.sum(h*p)))))
    scaling = PairHamiltonianScale(47, 7, 1.2)
    result = native_pair_contact_scf(calc, reference, h, scaling,
        density_tolerance=1e-10, orbital_tolerance=1e-10, energy_tolerance=1e-11)
    hh = h+scaling.correction(h, state.atomic_numbers, state.ao_atom)
    ee, cc = eigh(hh);oo, _ = spin_fermi_occupations(ee, 2, temperature_kelvin=temperature)
    expected = np.array([(cc*oo)@cc.T, np.zeros((2, 2))])
    np.testing.assert_allclose(result.density, expected, atol=1e-10, rtol=0)
    assert result.energy_hartree == pytest.approx(
        float(np.sum(ee*oo))+2.+electronic_entropy_energy(oo, np.zeros(2), temperature), abs=1e-11)


@pytest.mark.parametrize('args', [(47, 47, 1.), (47, 7, -1.), (47, 7, np.inf)])
def test_invalid_pair_settings_are_rejected(args):
    with pytest.raises(ValueError):
        PairHamiltonianScale(*args)


def test_bare_metal_hamiltonian_is_exactly_unchanged():
    h = np.array([[-.4, -.1], [-.1, -.4]])
    np.testing.assert_array_equal(
        PairHamiltonianScale(47, 7, 1.2).correction(h, [47, 47], [0, 1]), np.zeros_like(h))


def test_angular_channel_has_explicit_first_second_element_meaning():
    h = np.ones((5, 5));atoms = [0, 0, 1, 1, 2]
    numbers = [47, 7, 47];shells = ['5s', '5p', '2s', '2p', '5s']
    rule = PairHamiltonianScale(47, 7, 1.2, angular_channels=(('s', 'p'),))
    expected = np.zeros_like(h)
    expected[0, 3] = expected[3, 0] = expected[4, 3] = expected[3, 4] = .2
    np.testing.assert_allclose(rule.correction(h, numbers, atoms, shells), expected, atol=1e-16)
    with pytest.raises(ValueError):
        rule.correction(h, numbers, atoms)


def test_geometry_only_pair_repulsion_keeps_electronic_density():
    from matrix_gfn2.pair_repulsion_mixing import PairRepulsionOverride
    h = np.diag([-.8, .2]);x = np.array([[0., 0., 0.], [4., 0., 0.]])
    state = SimpleNamespace(atomic_numbers=np.array([47, 7]), ao_atom=np.array([0, 1]),
        coordinates_bohr=x, overlap=np.eye(2), coefficients=np.eye(2),
        alpha_occupations=np.array([1., 0.]), beta_occupations=np.zeros(2),
        electron_count=1, multiplicity=2)
    calc = SimpleNamespace(temperature_kelvin=300., _repulsion_alpha=np.array([2., 1.]),
        _effective_nuclear_charges=np.array([4., 3.]),
        _active_native_context=SimpleNamespace(scf_state_fock=lambda p: (h, float(np.sum(h*p)))))
    reference = SimpleNamespace(orbital_state=state, converged=True, energy_hartree=1.234)
    scaling = PairHamiltonianScale(47, 7)
    rule = PairRepulsionOverride(47, 7, .8, 8.)
    no_rep = native_pair_contact_scf(calc, reference, h, scaling)
    changed = native_pair_contact_scf(calc, reference, h, scaling, repulsion_override=rule)
    expected = rule.correction(state.atomic_numbers, x, calc._repulsion_alpha,
                               calc._effective_nuclear_charges)[0]
    np.testing.assert_array_equal(changed.density, no_rep.density)
    assert changed.energy_hartree-no_rep.energy_hartree == pytest.approx(expected, abs=1e-12)


def test_combined_contact_and_d4_matches_independent_energy_minimum():
    from scipy.optimize import minimize_scalar
    from matrix_gfn2.dispersion import D4AtomModel, D4ReferenceState, D4Parameters, prepare_d4_geometry
    from matrix_gfn2.pair_d4 import PairD4Correction, PairD4Override
    h = np.array([[-.2, -.03], [-.03, .15]])
    e, c = eigh(h);occ = np.array([1., 0.]);x = np.array([[0., 0., 0.], [4., 0., 0.]])
    state = SimpleNamespace(atomic_numbers=np.array([47, 7]), ao_atom=np.array([0, 1]),
        coordinates_bohr=x, overlap=np.eye(2), coefficients=c,
        alpha_occupations=occ, beta_occupations=np.zeros(2), electron_count=1, multiplicity=2)
    model = D4AtomModel(4., .2, 1.1, (D4ReferenceState(1., 0., (1., 2.)),))
    p = D4Parameters((.5, .5));models = (model, model)
    kernel = SimpleNamespace(coordinates_bohr=x, overlap=np.eye(2),
        d4_parameters=p, d4_models=models, d4_coordination=np.ones(2),
        d4_prepared=prepare_d4_geometry(x, np.ones(2), models, p),
        reference_multipoles=SimpleNamespace(charges=np.zeros(2)),
        _observables=lambda d: (None, SimpleNamespace(charges=-np.diag(d))))
    correction = PairD4Correction(kernel, state, [PairD4Override((47, 7), .8, 6.)])
    calc = SimpleNamespace(temperature_kelvin=300.,
        _active_native_context=SimpleNamespace(scf_state_fock=lambda d: (h, float(np.sum(h*d)))))
    reference = SimpleNamespace(orbital_state=state, converged=True, energy_hartree=float(e[0])+2.)
    scaling = PairHamiltonianScale(47, 7, 1.2)
    result = native_pair_contact_scf(calc, reference, h, scaling,
        pair_d4_correction=correction, density_tolerance=1e-10,
        orbital_tolerance=1e-10, energy_tolerance=1e-11)
    hh = h+scaling.correction(h, state.atomic_numbers, state.ao_atom)
    def energy(angle):
        v = np.array([np.cos(angle), np.sin(angle)]);d = np.outer(v, v)
        return float(np.sum(d*hh))+2.+correction.evaluate(d)[1]
    independent = minimize_scalar(energy, bounds=(-np.pi/2, np.pi/2), method='bounded',
                                  options=dict(xatol=1e-12))
    assert result.energy_hartree == pytest.approx(independent.fun, abs=1e-11)


def test_pair_radial_polynomial_replaces_the_existing_factor_only():
    from matrix_gfn2.pair_contact import PairHamiltonianPolynomial
    x = np.array([[0., 0., 0.], [4., 0., 0.], [0., 5., 0.]])
    state = SimpleNamespace(atomic_numbers=np.array([47, 7, 47]), ao_atom=np.array([0, 0, 1, 2]),
        ao_shell=('5s', '5p', '2p', '5p'), coordinates_bohr=x)
    h = np.ones((4, 4));old = .11561444;new = -.05
    calc = SimpleNamespace(_atom_parameters={47: SimpleNamespace(d4_covalent_radius_bohr=3.),
        7: SimpleNamespace(d4_covalent_radius_bohr=2.)},
        _orbital_parameters={(47, '5p'): SimpleNamespace(polynomial=old)})
    rule = PairHamiltonianPolynomial(47, 7, 'p', new)
    dh = rule.correction(calc, state, h)
    for i, atom in ((1, 0), (3, 2)):
        root = np.sqrt(np.linalg.norm(x[atom]-x[1])/2.5)
        expected = (1.+new*root)/(1.+old*root)
        assert h[i, 2]+dh[i, 2] == pytest.approx(expected, abs=1e-14)
    assert dh[0, 2] == 0
    assert dh[1, 3] == dh[3, 1] == 0
    np.testing.assert_array_equal(dh, dh.T)
    np.testing.assert_array_equal(PairHamiltonianPolynomial(47, 7, 'p', old).correction(calc, state, h),
                                  np.zeros_like(h))


def test_disjoint_scales_in_either_element_order():
    from matrix_gfn2.pair_contact import combined_scale_correction
    args = (np.ones((4, 4)), [47, 7], [0, 0, 1, 1], ['5s','5p','2s','2p'])
    a = PairHamiltonianScale(47, 7, 1.2, (('s','p'),))
    b = PairHamiltonianScale(7, 47, .9, (('s','p'), ('p','p')))
    h = combined_scale_correction((a, b), *args)
    np.testing.assert_allclose(h[:2, 2:], [[0., .2], [-.1, -.1]])
    np.testing.assert_array_equal(h, h.T)
    for other in (PairHamiltonianScale(7, 47, 1., (('p','s'),)), PairHamiltonianScale(47,7)):
        with pytest.raises(ValueError, match='Overlapping'):
            combined_scale_correction((a, other), np.zeros((4,4)), *args[1:])


def test_coordination_scales_only_first_center_and_selected_channel():
    h = np.ones((5, 5))
    args = (h, [47, 7, 47], [0, 0, 1, 2, 2], ['5s', '5p', '2p', '5s', '5p'])
    rule = PairHamiltonianScale(47, 7, 1.1, (('s', 'p'),), -.1)
    actual = rule.correction(*args, coordination=[0., 8., 3.])
    expected = np.zeros_like(h)
    expected[0, 2] = expected[2, 0] = .1
    expected[3, 2] = expected[2, 3] = -.2
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(rule.correction(*args, coordination=[0., 0., 3.]), actual)
    with pytest.raises(ValueError, match='Nonpositive'):
        rule.correction(*args, coordination=[0., 0., 12.])
    with pytest.raises(ValueError, match='coordination'):
        rule.correction(*args)


def test_joint_repulsions_add_once_and_preserve_density():
    from matrix_gfn2.pair_repulsion_mixing import PairRepulsionOverride
    h = np.diag([-.8, .2, .4])
    x = np.array([[0., 0., 0.], [4., 0., 0.], [0., 5., 0.]])
    state = SimpleNamespace(atomic_numbers=np.array([47, 7, 6]), ao_atom=np.arange(3),
        coordinates_bohr=x, overlap=np.eye(3), coefficients=np.eye(3),
        alpha_occupations=np.array([1., 0., 0.]), beta_occupations=np.zeros(3),
        electron_count=1, multiplicity=2)
    calc = SimpleNamespace(temperature_kelvin=300., _repulsion_alpha=np.ones(3),
        _effective_nuclear_charges=np.ones(3),
        _active_native_context=SimpleNamespace(scf_state_fock=lambda p: (h, float(np.sum(h*p)))))
    ref = SimpleNamespace(orbital_state=state, converged=True, energy_hartree=-.8)
    def run(rules):
        return native_pair_contact_scf(calc, ref, h, PairHamiltonianScale(47, 7),
                                       repulsion_override=rules)
    a = PairRepulsionOverride(47, 7, .8, 8.)
    b = PairRepulsionOverride(6, 47, .6, 3.)
    joint = run((a, b))
    np.testing.assert_array_equal(joint.density, run(None).density)
    assert joint.energy_hartree == pytest.approx(
        run(a).energy_hartree + run(b).energy_hartree - run(None).energy_hartree, abs=1e-12)
    with pytest.raises(ValueError, match='Repeated'):
        run((a, PairRepulsionOverride(7, 47, .7, 2.)))


def test_coordination_extrapolation_is_smooth_bounded_and_preserves_domain():
    rule = PairHamiltonianScale(47, 7, .84, (('p', 'p'),), .25,
                                coordination_reference=2.)
    c = np.array([0., .5, 1., 2.])
    np.testing.assert_array_equal(rule.effective_coordination(c), c)
    assert float(rule.effective_coordination(6.)) < .001
    assert float(rule.effective_coordination(1e100)) == 0.
    # The quartic taper preserves the first three derivatives at the join.
    h = .001
    y = rule.effective_coordination(np.array([2.-h, 2., 2.+h]))
    assert (y[2]-y[0])/(2*h) == pytest.approx(1., abs=1e-8)
    assert abs((y[2]-2*y[1]+y[0])/h**2) < 1e-6
    legacy = PairHamiltonianScale(47, 7, .84, (('p', 'p'),), .25)
    args = (np.ones((4,4)), [47,7,47], [0,1,2,2], ['5p','2p','5p','5s'])
    old = legacy.correction(*args,coordination=[2.,0.,6.])
    new = rule.correction(*args,coordination=[2.,0.,6.])
    assert new[0,1] == old[0,1]
    assert new[1,2] < old[1,2]
    assert new[1,3] == 0.
    np.testing.assert_array_equal(new,new.T)
    np.testing.assert_array_equal(new[np.ix_([0,2,3],[0,2,3])],np.zeros((3,3)))


@pytest.mark.parametrize('reference',[0.,-1.,np.inf,np.nan])
def test_coordination_extrapolation_rejects_invalid_domain(reference):
    with pytest.raises(ValueError,match='coordination reference'):
        PairHamiltonianScale(47,7,coordination_reference=reference)


def test_coordination_width_is_independent_of_calibration_domain():
    rule=PairHamiltonianScale(47,7,.84,(('p','p'),),.25,
                              coordination_reference=4.,coordination_width=1.)
    c=np.array([0.,2.,4.,6.,20.])
    actual=rule.effective_coordination(c)
    np.testing.assert_array_equal(actual[:3],c[:3])
    assert actual[3] < 1e-6
    assert actual[-1] == 0.
    for kw in [dict(coordination_width=1.),dict(coordination_reference=2.,coordination_width=0.),
               dict(coordination_reference=2.,coordination_width=-1.),dict(coordination_reference=2.,coordination_width=np.nan)]:
        with pytest.raises(ValueError,match='coordination width'):
            PairHamiltonianScale(47,7,**kw)


def test_explicit_geometry_energy_does_not_require_convergence_of_old_model():
    h=np.diag([-.8,.2]);state=SimpleNamespace(
        atomic_numbers=np.array([47,7]),ao_atom=np.arange(2),ao_shell=('5s','2p'),
        coordinates_bohr=np.array([[0.,0.,0.],[0.,0.,5.]]),overlap=np.eye(2),
        coefficients=np.eye(2),alpha_occupations=np.array([1.,0.]),
        beta_occupations=np.zeros(2),electron_count=1,multiplicity=2)
    calc=SimpleNamespace(temperature_kelvin=0.,
        _active_native_context=SimpleNamespace(scf_state_fock=lambda p:(h,float(np.sum(h*p)))))
    ref=SimpleNamespace(orbital_state=state,converged=False,energy_hartree=123.)
    rule=PairHamiltonianScale(47,7)
    with pytest.raises(ValueError,match='converged reference'):
        native_pair_contact_scf(calc,ref,h,rule)
    result=native_pair_contact_scf(calc,ref,h,rule,geometry_energy_hartree=.15)
    assert result.converged
    assert result.energy_hartree==pytest.approx(-.65,abs=1e-12)
    ref.energy_hartree=-999.
    repeated=native_pair_contact_scf(calc,ref,h,rule,geometry_energy_hartree=.15)
    assert repeated.energy_hartree==result.energy_hartree
    with pytest.raises(ValueError,match='finite geometry energy'):
        native_pair_contact_scf(calc,ref,h,rule,geometry_energy_hartree=np.nan)


def test_composed_channel_and_radial_factors_are_multiplicative():
    from matrix_gfn2.pair_contact import PairHamiltonianPolynomial, combined_pair_correction
    h = np.array([[-.8, .2], [.2, -.3]])
    old, new, factor = .1, .2, 1.3
    state = SimpleNamespace(atomic_numbers=np.array([47, 7]), ao_atom=np.arange(2),
        ao_shell=('5p', '2p'), coordinates_bohr=np.array([[0., 0., 0.], [4., 0., 0.]]))
    calc = SimpleNamespace(_atom_parameters={47: SimpleNamespace(d4_covalent_radius_bohr=2.),
        7: SimpleNamespace(d4_covalent_radius_bohr=2.)},
        _orbital_parameters={(47, '5p'): SimpleNamespace(polynomial=old)})
    radial = PairHamiltonianPolynomial(47, 7, 'p', new)
    scale = PairHamiltonianScale(47, 7, factor, (('p', 'p'),))
    delta = combined_pair_correction((scale, radial), calc, state, h)
    expected = h.copy()
    expected[0, 1] = expected[1, 0] = h[0, 1]*factor*(1+new*np.sqrt(2.))/(1+old*np.sqrt(2.))
    np.testing.assert_allclose(h+delta, expected, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(combined_pair_correction((radial, scale), calc, state, h), delta,
                               atol=1e-14, rtol=0.)
    with pytest.raises(ValueError, match='Repeated radial'):
        combined_pair_correction((radial, radial), calc, state, h)
    energies, coefficients = eigh(h)
    state.overlap, state.coefficients = np.eye(2), coefficients
    state.alpha_occupations, state.beta_occupations = np.array([1., 0.]), np.zeros(2)
    state.electron_count, state.multiplicity = 1, 2
    calc.temperature_kelvin = 0.
    calc._active_native_context = SimpleNamespace(scf_state_fock=lambda p: (h, float(np.sum(h*p))))
    reference = SimpleNamespace(orbital_state=state, converged=True, energy_hartree=energies[0]+.5)
    result = native_pair_contact_scf(calc, reference, h, (scale, radial))
    assert result.converged
    assert result.energy_hartree == pytest.approx(eigh(expected, eigvals_only=True)[0]+.5, abs=1e-11)


def test_element_charge_potential_preserves_neutral_cluster_energy_and_density():
    from matrix_gfn2.pair_contact import ElementChargePotential
    h, overlap = np.array([[-.7, -.1], [-.1, -.4]]), np.array([[1., .15], [.15, 1.]])
    energy, coefficients = eigh(h, overlap)
    occ = np.array([1., 0.])
    state = SimpleNamespace(atomic_numbers=np.array([47, 47]), ao_atom=np.arange(2),
        coordinates_bohr=np.array([[0., 0., 0.], [5., 0., 0.]]), overlap=overlap,
        coefficients=coefficients, alpha_occupations=occ, beta_occupations=occ,
        electron_count=2, multiplicity=1)
    calc = SimpleNamespace(atomic_numbers=(47, 47), _valence=np.ones(2), temperature_kelvin=0.,
        _active_native_context=SimpleNamespace(scf_state_fock=lambda p:(h, float(np.sum(h*p)))))
    reference = SimpleNamespace(orbital_state=state, converged=True, energy_hartree=2*energy[0]+.3)
    baseline = native_pair_contact_scf(calc, reference, h, ElementChargePotential(47, 0.))
    shifted = native_pair_contact_scf(calc, reference, h, ElementChargePotential(47, 8.))
    assert baseline.converged and shifted.converged
    np.testing.assert_allclose(shifted.density, baseline.density, atol=1e-11, rtol=0.)
    assert shifted.energy_hartree == pytest.approx(baseline.energy_hartree, abs=1e-11)
    gaps = np.diff(eigh(h+ElementChargePotential(47, 8.).correction(calc, state, h),
                        overlap, eigvals_only=True))
    np.testing.assert_allclose(gaps, np.diff(energy), atol=1e-12, rtol=0.)


def test_element_charge_potential_derivative_is_excess_metal_population():
    from matrix_gfn2.pair_contact import ElementChargePotential
    from matrix_gfn2.parameters import EV_PER_HARTREE
    h, overlap = np.array([[-.7, -.1], [-.1, -.4]]), np.array([[1., .15], [.15, 1.]])
    energies, coefficients = eigh(h, overlap)
    occ = np.array([1., 0.])
    state = SimpleNamespace(atomic_numbers=np.array([47, 7]), ao_atom=np.arange(2),
        coordinates_bohr=np.array([[0., 0., 0.], [5., 0., 0.]]), overlap=overlap,
        coefficients=coefficients, alpha_occupations=occ, beta_occupations=occ,
        electron_count=2, multiplicity=1)
    calc = SimpleNamespace(atomic_numbers=(47, 7), _valence=np.ones(2), temperature_kelvin=0.,
        _active_native_context=SimpleNamespace(scf_state_fock=lambda p:(h, float(np.sum(h*p)))))
    reference = SimpleNamespace(orbital_state=state, converged=True, energy_hartree=2*energies[0]+.3)
    def solve(shift):
        return native_pair_contact_scf(calc, reference, h, ElementChargePotential(47, shift))
    result = solve(.4)
    operator = ElementChargePotential(47, 1.).correction(calc, state, h)
    analytic = np.sum(result.density.sum(0)*operator)-1./EV_PER_HARTREE
    hstep = 1e-4
    finite = (solve(.4+hstep).energy_hartree-solve(.4-hstep).energy_hartree)/(2*hstep)
    assert analytic == pytest.approx(finite, abs=1e-10)
