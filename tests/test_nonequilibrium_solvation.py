"""Independent identities, finite differences and EPOC/APOC/SATI handoffs."""
from dataclasses import replace
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from matrix_epoc import CPCMConfinement, NonequilibriumCPCM
from matrix_apoc import (
    ElectronicState, ExcitedState, ApocSolvationIntegrals,
    apoc_solvation_source, solvation_fock_ao,
)
from matrix_trinity import (
    ElectronicSolvationSample, NonequilibriumCartesianEnergy,
    vertical_solvation_transition, NativeCartesianModalPotential,
)
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE


@pytest.fixture(scope="module", params=[(6., 6., 6.), (7., 6., 5.)])
def model(request):
    cavity = CPCMConfinement(np.zeros(3), np.array(request.param), np.eye(3), maximum_degree=3)
    return NonequilibriumCPCM.compile(cavity, static_dielectric=78.4, optical_dielectric=1.8)


XYZ = np.array([[-.8, .2, -.1], [.9, -.3, .4]])


def source(model, q=(-.3, .3), state="S0", xyz=XYZ):
    return model.site_source(xyz, q, state_id=state, source_id=state + ':density')


def test_preparation_reorganization_and_field(model):
    a, b = source(model), source(model, (-.5, .5), "S1")
    frozen = model.freeze(a)
    ra, rb = model.evaluate(a, frozen), model.evaluate(b, frozen)
    assert_allclose(ra.energy_hartree, ra.equilibrium_energy_hartree, atol=1e-15)
    assert_allclose(ra.reorganization_energy_hartree, 0., atol=1e-15)
    assert rb.reorganization_energy_hartree > 0
    assert_allclose(rb.energy_hartree - rb.equilibrium_energy_hartree,
                    rb.reorganization_energy_hartree, atol=1e-15)
    assert_allclose(rb.energy_hartree, rb.fast_energy_hartree + rb.slow_interaction_hartree
                    + rb.slow_preparation_hartree, atol=1e-15)
    expected = model.conductor.modal_values(XYZ) @ np.array(rb.reaction_coefficients)
    assert_allclose(model.reaction_potential(XYZ, b, frozen), expected)


def test_independent_central_charge_born_limit():
    radius, qa, qb = 6., .3, .7
    model = NonequilibriumCPCM.compile(
        CPCMConfinement(np.zeros(3), np.full(3, radius), np.eye(3), maximum_degree=2),
        static_dielectric=80., optical_dielectric=2.,
    )
    a = source(model, [qa], xyz=np.zeros((1, 3)))
    b = source(model, [qb], "ion", xyz=np.zeros((1, 3)))
    result = model.evaluate(b, model.freeze(a))
    f0, fi = 1-1/80., 1-1/2.
    expected = (-.5*fi*qb**2 - (f0-fi)*qa*qb + .5*(f0-fi)*qa**2)/radius
    assert_allclose(result.energy_hartree, expected, atol=1e-14)
    assert_allclose(result.reorganization_energy_hartree, .5*(f0-fi)*(qb-qa)**2/radius, atol=1e-14)


@pytest.mark.parametrize('static,optical', [(1., 1.), (2., 2.), (np.inf, 2.)])
def test_dielectric_limits(model, static, optical):
    m = replace(model, static_dielectric=static, optical_dielectric=optical)
    a, b = source(m), source(m, (-.5, .5), "S1")
    frozen = m.freeze(a)
    result = m.evaluate(b, frozen)
    if static == optical:
        assert_allclose(frozen.coefficients, 0, atol=0)
        assert_allclose(result.energy_hartree, result.equilibrium_energy_hartree, atol=1e-15)
    if static == 1:
        assert result.energy_hartree == 0
        assert_allclose(m.site_derivatives(XYZ, [-.5, .5], frozen, state_id='S1', source_id='b').hessian_hartree_per_bohr2, 0)
    assert m.restore_frozen(json.loads(json.dumps(frozen.to_record()))) == frozen


@pytest.mark.parametrize('static,optical', [(0., 1.), (2., 3.), (np.nan, 1.), (80., np.inf), (80., .9), (True, 1.)])
def test_invalid_dielectrics(model, static, optical):
    with pytest.raises(ValueError):
        replace(model, static_dielectric=static, optical_dielectric=optical)


def test_cartesian_gradient_and_hessian_finite_differences(model, record_property):
    frozen = model.freeze(source(model))
    q = [-.5, .5]
    result = model.site_derivatives(XYZ, q, frozen, state_id='S1', source_id='b')
    step = 2e-5
    numerical_g = np.empty(XYZ.size)
    numerical_h = np.empty((XYZ.size, XYZ.size))
    for k in range(XYZ.size):
        delta = np.zeros(XYZ.size); delta[k] = step
        xp, xm = XYZ+delta.reshape(XYZ.shape), XYZ-delta.reshape(XYZ.shape)
        rp = model.site_derivatives(xp, q, frozen, state_id='S1', source_id='bp')
        rm = model.site_derivatives(xm, q, frozen, state_id='S1', source_id='bm')
        numerical_g[k] = (rp.energy_hartree-rm.energy_hartree)/(2*step)
        numerical_h[:, k] = (rp.gradient_hartree_per_bohr-rm.gradient_hartree_per_bohr)/(2*step)
    record_property("gradient_max_abs_error", float(np.max(np.abs(result.gradient_hartree_per_bohr-numerical_g))))
    record_property("hessian_max_abs_error", float(np.max(np.abs(result.hessian_hartree_per_bohr2-numerical_h))))
    assert_allclose(result.gradient_hartree_per_bohr, numerical_g, atol=2e-10, rtol=1e-7)
    assert_allclose(result.hessian_hartree_per_bohr2, numerical_h, atol=2e-10, rtol=1e-7)
    assert_allclose(result.hessian_hartree_per_bohr2, result.hessian_hartree_per_bohr2.T, atol=1e-14)


def test_modal_response_chain_rule(model):
    a = source(model); frozen = model.freeze(a)
    n = len(a.moments)
    rng = np.random.default_rng(14)
    j = rng.normal(size=(n, 2))*.03
    h = rng.normal(size=(n, 2, 2))*.01
    h = .5*(h+h.swapaxes(1, 2))
    base = np.array(a.moments)*1.2
    def evaluate(x):
        moments = base + j@x + .5*np.einsum('mij,i,j->m', h, x, x)
        s = model.source(moments, state_id='S1', source_id='response', geometry_id=a.geometry_id)
        jac = j+np.einsum('mij,j->mi', h, x)
        return model.modal_derivatives(s, frozen, jac, h)
    result, g, hh = evaluate(np.zeros(2))
    for i in range(2):
        delta = np.zeros(2); delta[i] = 1e-5
        rp, gp, _ = evaluate(delta); rm, gm, _ = evaluate(-delta)
        assert_allclose(g[i], (rp.energy_hartree-rm.energy_hartree)/2e-5, atol=1e-9)
        assert_allclose(hh[:, i], (gp-gm)/2e-5, atol=1e-9)
    with pytest.raises(ValueError):
        model.modal_derivatives(a, frozen, j, np.full_like(h, np.nan))


def test_frozen_integrity_and_cavity_rejection(model):
    a = source(model); frozen = model.freeze(a)
    record = json.loads(json.dumps(frozen.to_record()))
    record['coefficients'][0] += 1
    with pytest.raises(ValueError, match='checksum'):
        model.restore_frozen(record)
    with pytest.raises(ValueError):
        model.evaluate(a, replace(frozen, preparation_energy_hartree=100.))
    with pytest.raises(ValueError):
        replace(model, optical_dielectric=2.).evaluate(a, frozen)
    other = NonequilibriumCPCM.compile(
        replace(model.conductor.confinement, center_bohr=np.array([.01, 0, 0])),
        static_dielectric=78.4, optical_dielectric=1.8)
    with pytest.raises(ValueError):
        other.evaluate(a, frozen)
    with pytest.raises(ValueError):
        model.site_source([[np.nan, 0, 0]], [1], state_id='x', source_id='x')
    with pytest.raises(ValueError):
        model.site_source([[100., 0, 0]], [1], state_id='x', source_id='x')


def electronic_state(*, spin=False):
    difference = np.diag([-.4, .4])
    return ElectronicState(
        atomic_numbers=np.array([1, 1]), coordinates_bohr=XYZ,
        overlap_ao=np.eye(2), mo_coefficients=(np.eye(2),)* (2 if spin else 1),
        mo_occupations=(np.array([1., 0]),)*2 if spin else (np.array([2., 0]),),
        excited_states=(ExcitedState(1, np.array([[0., 8.], [0., 0.]]), difference_density_ao=difference),),
    )


def operators(model, state):
    values = model.conductor.modal_values(XYZ)
    integrals = np.zeros((len(model.conductor.modes), 2, 2))
    integrals[:, 0, 0], integrals[:, 1, 1] = values[0], values[1]
    integrals[:, 0, 1] = integrals[:, 1, 0] = .1*values[0]
    return ApocSolvationIntegrals.bind(model, state, integrals, provenance='synthetic discrete AO oracle')


@pytest.mark.parametrize('spin', [False, True])
def test_apoc_ground_excited_density_and_fock(model, spin):
    state = electronic_state(spin=spin); op = operators(model, state)
    a = apoc_solvation_source(model, state, op)
    b = apoc_solvation_source(model, state, op, excited_state_id=1)
    assert_allclose(a.moments, source(model, [-1., 1.]).moments, atol=1e-14)
    assert_allclose(b.moments, source(model, [-.6, .6]).moments, atol=1e-14)
    frozen = model.freeze(a)
    fock = solvation_fock_ao(model, b, frozen, op)
    # Independent density finite differences, not a second Fock formula.
    for i, k in [(0, 0), (1, 1), (0, 1)]:
        multiplier = 1 if i == k else 2
        perturb = -1e-5 * multiplier * op.integrals[:, i, k]
        def energy(delta):
            s = model.source(np.array(b.moments)+delta, state_id='S1', source_id='fd', geometry_id=b.geometry_id)
            return model.evaluate(s, frozen).energy_hartree
        assert_allclose(fock[i, k], (energy(perturb)-energy(-perturb))/(2e-5*multiplier), atol=1e-10)
    with pytest.raises(ValueError):
        op.integrals.setflags(write=True)


def test_apoc_invalid_state_integrals_and_geometry(model):
    state = electronic_state(); op = operators(model, state)
    with pytest.raises(ValueError):
        apoc_solvation_source(model, replace(state, coordinates_bohr=XYZ+.01), op)
    with pytest.raises(ValueError):
        apoc_solvation_source(model, state, op, excited_state_id=2)
    root = replace(state.excited_states[0], difference_density_ao=None)
    with pytest.raises(ValueError):
        apoc_solvation_source(model, replace(state, excited_states=(root,)), op, excited_state_id=1)
    root = replace(state.excited_states[0], difference_density_ao=np.eye(2))
    with pytest.raises(ValueError, match='electron count'):
        apoc_solvation_source(model, replace(state, excited_states=(root,)), op, excited_state_id=1)
    with pytest.raises(ValueError):
        ApocSolvationIntegrals.bind(model, state, np.zeros((1, 2, 2)), provenance='bad')


def test_sati_absorption_emission_and_energy_conventions(model):
    a, b = source(model), source(model, [-.5, .5], 'S1')
    f0, f1 = model.freeze(a), model.freeze(b)
    sa = ElectronicSolvationSample(a, 0., 'vacuum_expectation', 'provided_density')
    sb = ElectronicSolvationSample(b, .15, 'vacuum_expectation', 'provided_density')
    absorption = vertical_solvation_transition(model, f0, sa, sb, process='absorption')
    emission = vertical_solvation_transition(model, f1, sb, sa, process='emission')
    lam = model.evaluate(b, f0).reorganization_energy_hartree
    assert_allclose(absorption.photon_energy_hartree-emission.photon_energy_hartree, 2*lam, atol=1e-14)
    ea = replace(sa, energy_hartree=model.evaluate(a, f0).equilibrium_energy_hartree, energy_convention='equilibrium_free_energy')
    eb = replace(sb, energy_hartree=.15+model.evaluate(b, f0).equilibrium_energy_hartree, energy_convention='equilibrium_free_energy')
    assert vertical_solvation_transition(model, f0, ea, eb, process='absorption') == absorption
    for initial, final, frozen in [(sb, sa, f0), (sa, replace(sb, source=source(model, [-.5,.5], 'S1', XYZ+.01)), f0)]:
        with pytest.raises(ValueError):
            vertical_solvation_transition(model, frozen, initial, final, process='absorption')
    with pytest.raises(ValueError):
        replace(sa, energy_convention='embedded_scf_total')


def test_sati_cartesian_native_modal_callback(model):
    frozen = model.freeze(source(model))
    def provider(xyz_angstrom):
        xyz = xyz_angstrom/BOHR_TO_ANGSTROM
        s = source(model, [-.5, .5], 'S1', xyz)
        return ElectronicSolvationSample(s, .15, 'vacuum_expectation', 'provided_density')
    callback = NonequilibriumCartesianEnergy(model, frozen, provider, 'S1')
    xyz_angstrom = XYZ*BOHR_TO_ANGSTROM
    energy = callback(xyz_angstrom)
    displacement = np.zeros((1, 2, 3)); displacement[0, 1, 0] = .1
    potential = NativeCartesianModalPotential(xyz_angstrom, displacement, callback, energy, 'neq:demo')
    q = np.array([[0.], [.1], [-.1]])
    expected = [(callback(xyz_angstrom+x[0]*displacement[0])-energy)*CM_PER_HARTREE for x in q]
    assert_allclose(potential(q), expected, atol=1e-10)
    bad = NonequilibriumCartesianEnergy(model, frozen, lambda xyz: provider(xyz+.01), 'S1')
    with pytest.raises(ValueError, match='geometry'):
        bad(xyz_angstrom)
