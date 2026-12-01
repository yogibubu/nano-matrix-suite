from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from matrix_trinity import (
    HDCPolynomialEnergy, SAMVPT2Field, hdc_isospectral_frame,
    sam_hdc_polynomial_energy, solve_sam_hdc_polynomial,
)
from matrix_sentinel.quantum_wang_landau import (
    _certified_polynomial_cutoff, _cubic_energy, _cubic_terms, _energy_cm,
    sample_integer_quadratic_wang_landau,
)


def test_x_y_conventions_and_wl_agree():
    y = np.zeros((2,)*3)
    y[0, 0, 0] = -6.
    for key in set(permutations((0, 0, 1))):
        y[key] = 4.
    m = HDCPolynomialEnergy(10., [100., 130.], [[-2., 3.], [3., -1.]], y)
    states = np.array([[0,0], [1,0], [2,0], [3,0], [2,1], [1,2]])
    energies = m.energies(states)
    for row, e in zip(states, energies):
        assert e == pytest.approx(10 + _energy_cm(row, m.fundamentals_cm, m.x_matrix_cm)
                                + _cubic_energy(row, _cubic_terms(y)))
    assert energies[3] == pytest.approx(10+300-12-6)
    assert not m.x_matrix_cm.flags.writeable
    with pytest.raises(ValueError, match="symmetric"):
        HDCPolynomialEnergy(0., [100., 130.], np.eye(2), y + np.arange(8).reshape(2,2,2))


def test_cubic_domain_rejects_descending_branch_before_negative_energy():
    nu = np.array([100.])
    x = np.zeros((1,1))
    y = np.full((1,1,1), -20.)
    cutoff, upper = _certified_polynomial_cutoff(nu, x, y, 20)
    assert cutoff == 4
    m = HDCPolynomialEnergy(0., nu, x, y)
    e = m.energies(np.arange(cutoff+1)[:,None])
    assert np.all(np.diff(e) > 0) and np.max(e) < upper
    assert m.energies(np.array([[5]]))[0] > 0  # positivity alone would miss the turning point


def test_isospectral_frame_continuous_through_cubic_quartic_crossing():
    v = np.array([[0., 2.], [2., 0.]])
    q = np.diag([.3, -.3])
    results = []
    for d in [-1e-7, 0., 1e-7]:
        e = np.array([d/2+.3, -d/2-.3])
        r = hdc_isospectral_frame([d/2,-d/2], v, q, e, reference_scale_cm=10.)
        np.testing.assert_allclose(r.energies_cm, np.sort(e), atol=0.)
        results.append(r)
    assert np.linalg.norm(results[0].hamiltonian_cm-results[2].hamiltonian_cm) < 1e-6
    np.testing.assert_allclose(results[0].eigenvectors @ np.diag([1.,0.]) @ results[0].eigenvectors.conj().T,
                               results[2].eigenvectors @ np.diag([1.,0.]) @ results[2].eigenvectors.conj().T, atol=1e-7)


def test_isospectral_frame_recovers_second_order_wavefunctions():
    e0 = np.array([0., 7., 15.])
    v = np.array([[0.,.2,.1],[.2,0.,.3],[.1,.3,0.]])
    q = np.array([[.1,.02,0.],[.02,-.1,.03],[0.,.03,.04]])
    errors = []
    for lam in [.1,.05]:
        diagonal = np.diag(q).copy()
        for i in range(3):
            diagonal[i] += sum(v[i,j]**2/(e0[i]-e0[j]) for j in range(3) if j != i)
        r = hdc_isospectral_frame(e0, lam*v, lam**2*q, e0+lam**2*diagonal, reference_scale_cm=7.)
        _, u = np.linalg.eigh(np.diag(e0)+lam*v+lam**2*q)
        errors.append(np.linalg.norm(abs(r.eigenvectors)**2-abs(u)**2))
    assert errors[0]/errors[1] > 7.8


def test_modal_polynomial_energy_and_separability():
    f = SAMVPT2Field(np.array([400.,630.]), np.zeros((2,)*3), np.zeros((2,)*4))
    m = sam_hdc_polynomial_energy(f)
    np.testing.assert_allclose(m.fundamentals_cm, f.frequencies_cm)
    np.testing.assert_allclose(m.x_matrix_cm, 0.)
    r = solve_sam_hdc_polynomial(f, m, maximum_total_quanta=3)
    assert len(r.basis) == 16  # complete product, not a global shell
    np.testing.assert_allclose(r.energies_cm, np.sort(m.energies(r.basis)))
    np.testing.assert_allclose(r.eigenvectors.conj().T@r.eigenvectors, np.eye(16), atol=1e-14)
    with pytest.raises(ValueError, match="coordinate"):
        solve_sam_hdc_polynomial(f, replace(m, coordinate_id="different"))


@pytest.mark.parametrize("walkers", [1, 8])
def test_y_wang_landau_finite_partition(walkers):
    if walkers > 1:
        pytest.importorskip("torch")
    nu = np.array([100.])
    x = np.zeros((1,1))
    y = np.full((1,1,1), -20.)
    m = HDCPolynomialEnergy(0., nu, x, y)
    r = sample_integer_quadratic_wang_landau(nu, x, y_tensor_cm=y,
        max_total_quanta=20, inverse_temperatures=np.array([.01]),
        energy_bins=8, steps=20000 if walkers > 1 else 30000, walkers=walkers, seed=41)
    assert r.max_total_quanta == 4
    assert r.truncated_by_positive_energy
    assert np.sum(r.density_of_states) == pytest.approx(5.)
    exact = np.sum(np.exp(-.01*m.energies(np.arange(5)[:,None])))
    assert r.partition_sums[0] == pytest.approx(exact, rel=.08)


def test_transition_state_polynomial_excludes_reactive_mode_and_counts_once():
    from matrix_trinity import (TransitionStateField, solve_transition_state_normal_form,
                                transition_state_hdc_polynomial_energy, sample_transition_state_wang_landau)
    f = TransitionStateField([-100., 40., 70.], np.zeros((3,)*3), np.zeros((3,)*4),
                             barrier_energy_cm=500.)
    nf = solve_transition_state_normal_form(f)
    m = transition_state_hdc_polynomial_energy(nf, .2)
    assert len(m.fundamentals_cm) == 2
    assert m.zero_point_cm == pytest.approx(500.+20.+55.)
    np.testing.assert_allclose(m.fundamentals_cm, [40.,70.])
    np.testing.assert_allclose(m.x_matrix_cm, 0., atol=1e-12)
    result = sample_transition_state_wang_landau(nf, .2, max_total_quanta=2,
        energy_bins=5, steps=100, temperatures_K=(300.,), seed=1)
    assert result['stable_mode_count'] == 2
    assert not result['reactive_coordinate_is_bound']
    assert not result['reaction_rate_claimed']


def test_rotational_convolution_preserves_counts_and_exact_partition_product():
    from types import SimpleNamespace
    from matrix_trinity import convolve_hdc_rotational_levels
    from matrix_chem import Phy, get_physical_constants
    c = get_physical_constants()
    beta = c[Phy.PLANCK]*c[Phy.C_LIGHT]/(c[Phy.BOLTZMANN]*300.)
    v = SimpleNamespace(energy_bin_edges_cm=np.array([0.,10.,20.]),
        density_of_states=np.array([1.,2.]), temperatures_K=np.array([300.]),
        log_partition_vibrational=np.array([.5]), internal_energy_kj_mol=np.array([1.]),
        entropy_j_mol_K=np.array([2.]),heat_capacity_j_mol_K=np.array([3.]))
    e = np.array([0.,17.,41.])
    g = np.array([1.,3.,5.])
    r = convolve_hdc_rotational_levels(v,e,g)
    assert np.sum(r['density_of_states']) == pytest.approx(27.)
    assert r['log_partition_rovibrational'][0] == pytest.approx(.5+np.log(g@np.exp(-beta*e)))
    centers = (r['energy_bin_edges_cm'][1:]+r['energy_bin_edges_cm'][:-1])/2
    expected_first = (np.array([5.,15.])@v.density_of_states)*sum(g)+sum(v.density_of_states)*(g@e)
    assert centers@r['density_of_states'] == pytest.approx(expected_first)
    assert not r['extra_symmetry_division_applied']
    with pytest.raises(ValueError, match="nonnegative"):
        convolve_hdc_rotational_levels(v,[-1.],[1.])


def test_compiled_increment_matches_direct_sparse_y_energy_for_many_modes():
    from matrix_sentinel._quantum_wl_cpu import _increment
    rng = np.random.default_rng(22)
    nu = np.arange(9)*13.71+101.37
    x = rng.normal(size=(9,9))*.1
    x = (x+x.T)/2
    y = np.zeros((9,)*3)
    for key in set(permutations((0,3,3))):
        y[key] = -.173
    y[8,8,8] = .217
    model = HDCPolynomialEnergy(0.,nu,x,y)
    terms = _cubic_terms(y)
    keys = np.array([key for key,_ in terms],np.int64)
    coefficients = np.array([v for _,v in terms])
    for _ in range(30):
        state = rng.integers(0,3,9)
        move = np.zeros(9,np.int64)
        move[rng.integers(9)] += 1
        remove = rng.integers(9)
        if state[remove]:
            move[remove] -= 1
        candidate = state+move
        delta = _increment(state,candidate,move,nu,x,np.empty((9,0)),keys,coefficients)
        np.testing.assert_allclose(delta,np.diff(model.energies(np.array([state,candidate])))[0],atol=2e-11)


def test_compiled_incremental_walk_does_not_lose_exact_ground_origin():
    nu = np.array([101.371,317.234])
    x = np.array([[-3.123,-.731],[-.731,-2.347]])
    r = sample_integer_quadratic_wang_landau(nu,x,max_total_quanta=8,
        inverse_temperatures=np.array([.01]),energy_bins=80,
        steps=300000,walkers=8,seed=19)
    states = np.array([(i,j) for i in range(9) for j in range(9-i)])
    exact = np.sum(np.exp(-.01*HDCPolynomialEnergy(0.,nu,x).energies(states)))
    assert r.ground_bin_isolated
    assert r.ground_bin_state_count == pytest.approx(1.,rel=.05)
    assert r.partition_sums[0] == pytest.approx(exact,rel=.05)
