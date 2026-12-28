"""Reduced coefficient equations versus the retained full contraction."""

from itertools import permutations, product
from math import comb, factorial
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import SonicMomentumPropertyDerivatives, SonicPropertyDerivatives, SonicVPT2Input
from matrix_trinity.gvpt2_spectroscopy import _curvilinear_basis_moments_by_order
from matrix_trinity.reduced_transition_polynomials import (
    ResonantTransitionPolynomialError, evaluate_reduced_transition,
    prepare_reduced_transition_field, reduced_property_coefficients,
)


def _case(n, metric, seed=1907):
    rng = np.random.default_rng(seed)
    omega = np.array((910.0, 1483.0, 2171.0))[:n]
    def symmetric(rank):
        raw = rng.normal(size=(n,) * rank) * 30
        return sum(raw.transpose(p) for p in permutations(range(rank))) / factorial(rank)
    f3, f4 = symmetric(3), symmetric(4)
    g1, g2 = (rng.normal(size=(n,) * rank) * (4 if metric else 0) for rank in (3, 4))
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = (g2 + g2.swapaxes(0, 1)) / 2
    g2 = (g2 + g2.swapaxes(2, 3)) / 2
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    field = SonicVPT2Input(
        np.diag((omega / HESSIAN_EIGENVALUE_TO_CM)**2),
        np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma) / CM_PER_HARTREE,
        np.einsum("ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        np.eye(n),
        np.einsum("ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma) / scale,
        np.einsum("ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma) / scale,
        0.0,
    )
    # A three-quantum hot transition from a fundamental can end at four quanta.
    states = tuple(s for s in product(range(5), repeat=n) if sum(s) <= 4)
    result = SimpleNamespace(frequencies_cm=omega, states=states, blocks=())
    return rng, (omega, f3, f4, g1, g2), field, result


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("metric", (False, True))
@pytest.mark.parametrize("momentum", (False, True))
def test_all_reduced_multimode_classes_and_occupations(n, metric, momentum):
    rng, tensors, field, result = _case(n, metric)
    # Do not impose spurious symmetry on the momentum index of a property.
    arrays = tuple(rng.normal(size=(2,) + (n,) * rank) for rank in (1, 2, 3))
    derivatives = (SonicMomentumPropertyDerivatives if momentum else SonicPropertyDerivatives)(*arrays)
    coefficients = reduced_property_coefficients(
        prepare_reduced_transition_field(*tensors), *arrays, momentum=momentum)
    initials = [(0,) * n, *[tuple(int(i == j) for i in range(n)) for j in range(n)],
                (2,) + (0,) * (n - 1), (1, 1) + (0,) * (n - 2)]
    for initial in initials:
        full = _curvilinear_basis_moments_by_order(
            result, derivatives, 2, field, momentum=momentum,
            initial_state=initial, explicit_formulas=False)
        for order, polynomial in enumerate(coefficients):
            reduced = np.array([evaluate_reduced_transition(polynomial, initial, final, 2)
                                for final in result.states])
            np.testing.assert_allclose(reduced, full[order], atol=2e-12, rtol=2e-12)


def test_operational_route_uses_reduction_and_reuses_field(monkeypatch):
    import matrix_trinity.gvpt2_spectroscopy as spectroscopy
    import matrix_trinity.reduced_transition_polynomials as reduction
    rng, _tensors, field, result = _case(3, True)
    calls = []
    prepare = reduction.prepare_reduced_transition_field
    def counted(*args, **kwargs):
        calls.append(1)
        return prepare(*args, **kwargs)
    def no_state_sum(*args, **kwargs):
        raise AssertionError("nonresonant reduced route entered the full state contraction")
    monkeypatch.setattr(reduction, "prepare_reduced_transition_field", counted)
    monkeypatch.setattr(spectroscopy, "_canonical_cubic_terms", no_state_sum)
    cache = {}
    for components, momentum in ((3, False), (6, False), (3, True), (9, False), (27, False)):
        arrays = tuple(rng.normal(size=(components,) + (3,) * rank) for rank in (1, 2, 3))
        derivatives = (SonicMomentumPropertyDerivatives if momentum else SonicPropertyDerivatives)(*arrays)
        for initial in ((0, 0, 0), (1, 0, 0)):
            orders = spectroscopy._curvilinear_basis_moments_by_order(
                result, derivatives, components, field, momentum=momentum,
                initial_state=initial, transition_backend="reduced", _reduced_cache=cache)
            assert all(a.shape == (len(result.states), components) for a in orders)
            assert all(np.all(np.isfinite(a)) for a in orders)
    assert len(calls) == 1


def test_exact_fermi_resonance_is_not_silently_divided_or_removed():
    f3 = np.zeros((2, 2, 2))
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 2.0
    with pytest.raises(ResonantTransitionPolynomialError, match="selected-polyad"):
        prepare_reduced_transition_field(
            np.array((1000., 2000.)), f3, np.zeros((2,) * 4),
            np.zeros((2,) * 3), np.zeros((2,) * 4))


def test_reduced_coefficients_are_covariant_under_mode_sign_changes():
    rng, tensors, _field, result = _case(3, True)
    omega, f3, f4, g1, g2 = tensors
    sign = np.array((-1., 1., -1.))
    factors = {r: np.prod(np.array(np.meshgrid(*([sign] * r), indexing="ij")), axis=0)
               for r in (1, 2, 3, 4)}
    arrays = tuple(rng.normal(size=(2,) + (3,) * rank) for rank in (1, 2, 3))
    transformed = prepare_reduced_transition_field(
        omega, f3 * factors[3], f4 * factors[4], g1 * factors[3], g2 * factors[4])
    for momentum in (False, True):
        original = reduced_property_coefficients(
            prepare_reduced_transition_field(*tensors), *arrays, momentum=momentum)
        changed = reduced_property_coefficients(
            transformed, *(a * factors[r] for r, a in enumerate(arrays, 1)), momentum=momentum)
        for initial in ((0, 0, 0), (0, 0, 1)):
            for final in result.states:
                phase = np.prod(sign ** (np.array(initial) + final))
                for p, q in zip(original, changed, strict=True):
                    np.testing.assert_allclose(
                        evaluate_reduced_transition(q, initial, final, 2),
                        phase * evaluate_reduced_transition(p, initial, final, 2), atol=2e-12)


@pytest.mark.parametrize("momentum", (False, True))
def test_expanded_si_second_order_equation_matches_factorized_evaluator(momentum):
    """Evaluate the five displayed terms, independently of generator factoring."""
    from matrix_trinity.reduced_transition_polynomials import (
        _hamiltonian_coefficients, _property_coefficients,
    )
    rng, tensors, _field, _result = _case(2, True)
    omega, *force = tensors
    arrays = tuple(rng.normal(size=(1,) + (2,) * rank) for rank in (1, 2, 3))
    keys = tuple((bytes(v[:2]), bytes(v[2:]))
                 for v in product(range(5), repeat=4) if sum(v) <= 4)
    index = {key: i for i, key in enumerate(keys)}
    weights = np.zeros((len(keys),) * 3)
    # Direct evaluation of the printed binomial/delta definition; this does
    # not use the cached coefficient generator of the operational module.
    def choose(a, t):
        return np.prod([comb(x, y) if y <= x else 0 for x, y in zip(a, t, strict=True)])
    for bi, (a, b) in enumerate(keys):
        for ci, (c, d) in enumerate(keys):
            for t in product(range(5), repeat=2):
                if not any(t):
                    continue
                weight = np.prod([factorial(v) for v in t]) * (
                    choose(b, t) * choose(c, t) - choose(d, t) * choose(a, t))
                if not weight:
                    continue
                u = bytes(a[j] + c[j] - t[j] for j in range(2))
                v = bytes(b[j] + d[j] - t[j] for j in range(2))
                if (u, v) in index:
                    weights[index[u, v], bi, ci] += weight
    def vector(p):
        out = np.zeros(len(keys), complex)
        for key, value in p.items():
            out[index[key]] = np.asarray(value).reshape(-1)[0]
        return out
    c, h = map(vector, _hamiltonian_coefficients(*force))
    p0, p1, p2 = map(vector, _property_coefficients(*arrays, momentum))
    den = np.array([
        0 if u == v else 1 / np.dot(
            np.frombuffer(u, dtype=np.uint8).astype(int)
            - np.frombuffer(v, dtype=np.uint8).astype(int),
            omega,
        )
        for u, v in keys
    ])
    expanded = (
        p2
        - np.einsum("abc,b,c->a", weights, p1, c * den, optimize=True)
        - np.einsum("abc,b,c->a", weights, p0, h * den, optimize=True)
        + 0.5 * np.einsum("abc,cde,b,d,e,c,e->a", weights, weights, p0, c, c,
                           den, den, optimize=True)
        + 0.5 * np.einsum("abc,bde,d,e,c,e,c->a", weights, weights, p0, c, c,
                           den, den, optimize=True)
    )
    factored = reduced_property_coefficients(
        prepare_reduced_transition_field(*tensors), *arrays, momentum=momentum)[2]
    np.testing.assert_allclose(expanded, vector(factored), atol=2e-13, rtol=2e-13)


def test_energy_eta_b_reconstruction_preserves_property_coefficients():
    """The SI substitution of energy tensors retains every metric contraction."""
    rng, tensors, _field, result = _case(3, True)
    omega, f3, f4, g1, g2 = tensors
    eta = f4 + g2 + g2.transpose(2, 3, 0, 1)
    b = f4 + 2 * g2 + 4 * g2.transpose(0, 2, 1, 3)
    sym = lambda a: sum(a.transpose(p) for p in permutations(range(4))) / 24
    reconstructed = (3 * sym(eta) - sym(b)) / 2
    np.testing.assert_allclose(reconstructed, f4, atol=4e-14)
    arrays = tuple(rng.normal(size=(3,) + (3,) * rank) for rank in (1, 2, 3))
    original = reduced_property_coefficients(prepare_reduced_transition_field(*tensors), *arrays)
    equivalent = reduced_property_coefficients(prepare_reduced_transition_field(
        omega, f3, reconstructed, g1, g2), *arrays)
    for initial in ((0, 0, 0), (1, 0, 0)):
        for final in result.states:
            for p, q in zip(original, equivalent, strict=True):
                np.testing.assert_allclose(
                    evaluate_reduced_transition(p, initial, final, 3),
                    evaluate_reduced_transition(q, initial, final, 3), atol=2e-13)


@pytest.mark.parametrize("momentum", (False, True))
def test_cartesian_coriolis_cold_and_hot_moments_against_dense_angular_momentum(momentum):
    """Independent pi_a*pi_b matrices test the displayed SI Cartesian hot equations."""
    rng, tensors, _field, result = _case(2, False, seed=1941)
    omega, f3, f4, g1, _g2 = tensors
    zeta = rng.normal(size=(3, 2, 2))
    zeta = (zeta - zeta.swapaxes(1, 2)) / 2
    inverse_inertia = np.diag((1.1, 2.2, 3.1))
    angular = zeta * np.sqrt(omega[None, :] / omega[:, None])[None]
    kappa = np.einsum('ab,aki,blj->ijkl', inverse_inertia, angular, angular)
    kappa += kappa.swapaxes(2, 3).copy()
    levels = 8
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q0 = (lowering + lowering.T) / np.sqrt(2)
    p0 = 1j * (lowering.T - lowering) / np.sqrt(2)
    eye = np.eye(levels)
    q = (np.kron(q0, eye), np.kron(eye, q0))
    p = (np.kron(p0, eye), np.kron(eye, p0))
    angular_matrices = [sum(angular[a, i, j] * q[i] @ p[j]
                           for i, j in product(range(2), repeat=2)) for a in range(3)]
    coriolis = sum(inverse_inertia[a, b] * angular_matrices[a] @ angular_matrices[b] / 2
                   for a, b in product(range(3), repeat=2))
    encoded = sum(kappa[i, j, k, ell] * p[i] @ q[k] @ q[ell] @ p[j] / 4
                  for i, j, k, ell in product(range(2), repeat=4))
    low = [a * levels + b for a, b in product(range(5), repeat=2)]
    np.testing.assert_allclose(encoded[np.ix_(low, low)], coriolis[np.ix_(low, low)], atol=3e-13)
    assert np.max(abs(coriolis)) > 1
    h1 = sum(f3[i, j, k] * q[i] @ q[j] @ q[k] / 6
             for i, j, k in product(range(2), repeat=3))
    h2 = coriolis + sum(f4[i, j, k, ell] * q[i] @ q[j] @ q[k] @ q[ell] / 24
                       for i, j, k, ell in product(range(2), repeat=4))
    arrays = tuple(rng.normal(size=(1,) + (2,) * rank) for rank in (1, 2, 3))
    if momentum:
        d0 = sum(arrays[0][0, i] * p[i] for i in range(2))
        d1 = sum(arrays[1][0, i, j] * (p[i] @ q[j] + q[j] @ p[i]) / 2
                 for i, j in product(range(2), repeat=2))
        d2 = sum(arrays[2][0, i, j, k] * (p[i] @ q[j] @ q[k] + q[j] @ q[k] @ p[i]) / 4
                 for i, j, k in product(range(2), repeat=3))
    else:
        d0 = sum(arrays[0][0, i] * q[i] for i in range(2))
        d1 = sum(arrays[1][0, i, j] * q[i] @ q[j] / 2
                 for i, j in product(range(2), repeat=2))
        d2 = sum(arrays[2][0, i, j, k] * q[i] @ q[j] @ q[k] / 6
                 for i, j, k in product(range(2), repeat=3))
    energy = np.array([np.dot(omega, state) for state in product(range(levels), repeat=2)])
    def wave(state):
        index = state[0] * levels + state[1]
        inverse = energy[index] - energy
        inverse[index] = np.inf
        first = h1[:, index] / inverse
        second = (h2[:, index] + h1 @ first) / inverse
        return index, first, second
    reduced = reduced_property_coefficients(prepare_reduced_transition_field(
        omega, f3, f4, g1, kappa), *arrays, momentum=momentum)
    no_coriolis = reduced_property_coefficients(prepare_reduced_transition_field(
        omega, f3, f4, g1, np.zeros_like(kappa)), *arrays, momentum=momentum)
    maximum_coriolis = 0.0
    for initial in ((0, 0), (1, 0), (0, 1)):
        a, aa, ba = wave(initial)
        for final in result.states:
            f, af, bf = wave(final)
            reference = (
                d0[f, a],
                d1[f, a] + af.conj() @ d0[:, a] + d0[f] @ aa,
                d2[f, a] + af.conj() @ d1[:, a] + d1[f] @ aa
                + bf.conj() @ d0[:, a] + d0[f] @ ba + af.conj() @ d0 @ aa
                - 0.5 * (np.vdot(af, af) + np.vdot(aa, aa)) * d0[f, a],
            )
            actual = [evaluate_reduced_transition(poly, initial, final, 1)[0] for poly in reduced]
            np.testing.assert_allclose(actual, reference, atol=2e-12, rtol=2e-12)
            maximum_coriolis = max(maximum_coriolis, abs(actual[2]
                - evaluate_reduced_transition(no_coriolis[2], initial, final, 1)[0]))
    assert maximum_coriolis > 1e-6  # the comparison genuinely exercises Coriolis


@pytest.mark.parametrize("metric", (False, True))
def test_displayed_hot_fundamental_and_three_quantum_occupation_formulas(metric):
    rng, tensors, _field, _result = _case(3, metric)
    arrays = tuple(rng.normal(size=(2,) + (3,) * rank) for rank in (1, 2, 3))
    zero = bytes(3)
    initials = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 1, 0))
    for momentum in (False, True):
        coeff = reduced_property_coefficients(prepare_reduced_transition_field(*tensors),
                                             *arrays, momentum=momentum)
        for initial in initials:
            for i in range(3):
                ei = bytes(int(k == i) for k in range(3))
                final = tuple(a + b for a, b in zip(initial, ei, strict=True))
                expected = coeff[0].get((ei, zero), 0) + coeff[2].get((ei, zero), 0)
                for j, count in enumerate(initial):
                    ej = bytes(int(k == j) for k in range(3))
                    upper = bytes(a + b for a, b in zip(ei, ej, strict=True))
                    expected = expected + count * coeff[2].get((upper, ej), 0)
                expected = np.sqrt(initial[i] + 1) * expected
                actual = sum(evaluate_reduced_transition(p, initial, final, 2) for p in coeff)
                np.testing.assert_allclose(actual, expected, atol=2e-12)
            for increase in ((3, 0, 0), (2, 1, 0), (1, 1, 1)):
                final = tuple(a + b for a, b in zip(initial, increase, strict=True))
                factor = np.sqrt(np.prod([factorial(f) / factorial(a)
                                         for a, f in zip(initial, final, strict=True)]))
                expected = factor * coeff[2].get((bytes(increase), zero), np.zeros(2))
                actual = evaluate_reduced_transition(coeff[2], initial, final, 2)
                np.testing.assert_allclose(actual, expected, atol=2e-12)
