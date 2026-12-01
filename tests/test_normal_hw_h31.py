"""Independent dense-oscillator checks of normal-coordinate HW and H31."""
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.linalg import polar

from matrix_trinity import (curvilinear_normal_operators, rectilinear_watson_operators,
    rectilinear_watson_metric_jets, h31_contact, fundamental_taylor_dipole_orders,
    fundamental_taylor_basis, contract_normal_operators, ladder_polynomial_from_qp)
from matrix_rovib import (body_fixed_direction_cosines, h31_coupling_matrix,
                          fundamental_taylor_rovibrational_lines)
from matrix_rovib.native_rotor import angular_momentum_operators


def dense_oscillators(n, size):
    down = np.diag(np.sqrt(np.arange(1, size)), 1); up = down.T
    q = (up+down)/np.sqrt(2); p = 1j*(up-down)/np.sqrt(2)
    def embed(a, k):
        result = np.array([[1.]])
        for i in range(n):
            result = np.kron(result, a if i == k else np.eye(size))
        return result
    return [embed(q, k) for k in range(n)], [embed(p, k) for k in range(n)]


def model(n=1):
    w = np.array([820., 1640.])[:n]
    f3 = np.full((n,)*3, 3.); f4 = np.full((n,)*4, .8)
    mu = (np.diag([1.2, .8, .6]), np.full((3, 3, n), .013), np.full((3, 3, n, n), .001))
    z = np.zeros((3, n, n))
    if n == 2:
        z[:, 0, 1] = [.1, -.2, .15]; z[:, 1, 0] = -z[:, 0, 1]
    d = (np.array([.7, -.2, .1]), np.full((3, n), .3),
         np.full((3, n, n), .05), np.full((3, n, n, n), .01))
    return w, f3, f4, mu, z, d


def operators(curved=False, n=1):
    w, f3, f4, mu, z, d = model(n)
    if not curved:
        return rectilinear_watson_operators(w, f3, f4, mu, z, d,
            coordinate_id='qualified synthetic normals', provenance='independent oscillator fixture')
    g0, g1, g2 = rectilinear_watson_metric_jets(w, mu, z)
    g1[:n, :n] += .6; g2[:n, :n] += .08
    g2[:n, n:] += .02; g2[n:, :n] = g2[:n, n:].swapaxes(0, 1)
    return curvilinear_normal_operators(w, f3, f4, (g0, g1, g2), d, podolsky_cm=.07,
        coordinate_id='qualified synthetic normals', provenance='synthetic curved metric; not an electronic field')


@pytest.mark.parametrize('curved', [False, True])
def test_raw_operator_blocks_against_independent_qp_matrices(curved):
    n, size = 2, 9
    w, f3, f4, mu, z, d = model(n)
    g0, g1, g2 = rectilinear_watson_metric_jets(w, mu, z)
    if curved:
        g1[:n, :n] += .6; g2[:n, :n] += .08
        g2[:n, n:] += .02; g2[n:, :n] = g2[:n, n:].swapaxes(0, 1)
    o = operators(curved, n)
    q, p = dense_oscillators(n, size); eye = np.eye(size**n, dtype=complex)
    raw3 = np.zeros_like(eye); raw4 = eye*(.07 if curved else -np.trace(mu[0])/8)
    for i, j, k in product(range(n), repeat=3):
        raw3 += f3[i, j, k]/6*q[i]@q[j]@q[k]+g1[i, j, k]/2*p[i]@q[k]@p[j]
    for i, j, k, l in product(range(n), repeat=4):
        raw4 += f4[i, j, k, l]/24*q[i]@q[j]@q[k]@q[l]+g2[i, j, k, l]/4*p[i]@q[k]@q[l]@p[j]
    expected = [raw3, raw4]
    for r in (1, 2):
        for a in range(3):
            result = np.zeros_like(eye)
            for i in range(n):
                for ids in product(range(n), repeat=r):
                    qq = eye.copy()
                    for k in ids:
                        qq = qq@q[k]
                    result += g1[i, n+a, ids[0]]/2*(p[i]@qq+qq@p[i]) if r == 1 else g2[(i, n+a)+ids]/4*(p[i]@qq+qq@p[i])
            expected.append(result)
    # A dense oscillator truncates at its top boundary; compare an interior
    # projection after doing all products at the larger size.
    states = tuple(product(range(4), repeat=n)); indices = [i*size+j for i, j in states]
    actual = contract_normal_operators((o.h30, o.h40, *o.c21, *o.c31_bare), states)
    np.testing.assert_allclose(actual, np.array(expected)[:, indices][:, :, indices], atol=2e-13)
    if not curved:
        # Explicit pi^T mu pi verifies the Gvv2 term independently of G jets.
        pi = [sum((z[a, k, i]*np.sqrt(w[i]/w[k])*q[k]@p[i]
                   for k in range(n) for i in range(n)), np.zeros_like(eye)) for a in range(3)]
        pipi = sum((.5*mu[0][a, b]*pi[a]@pi[b] for a in range(3) for b in range(3)), np.zeros_like(eye))
        potential4 = sum((f4[ids]/24*q[ids[0]]@q[ids[1]]@q[ids[2]]@q[ids[3]]
                          for ids in product(range(n), repeat=4)), np.zeros_like(eye))
        wanted = pipi+potential4-eye*np.trace(mu[0])/8
        np.testing.assert_allclose(actual[1], wanted[np.ix_(indices, indices)], atol=3e-13)


@pytest.mark.parametrize('curved', [False, True])
def test_h31_contact_against_dense_commutators_with_resonance(curved):
    o = operators(curved, 2); contact = h31_contact(o)
    size = 8; states = tuple(product(range(size), repeat=2))
    energies = (np.array(states)+.5)@o.frequencies_cm
    a, *cc = contract_normal_operators((o.h30, *o.c21), states)
    bare = contract_normal_operators(o.c31_bare, states)
    gap = energies[:, None]-energies[None, :]
    mask = abs(gap) > .01
    def split(h):
        res = np.where(mask, 0, h); off = np.where(mask, h, 0)
        s = np.zeros_like(h); np.divide(-h, gap, out=s, where=mask)
        return res, off, s
    ar, ao, sa = split(a)
    def comm(x, y):
        return x@y-y@x
    low = [i for i, s in enumerate(states) if max(s) <= 2]
    actual = contract_normal_operators(contact.pre_elimination, states)
    retained = contract_normal_operators(contact.retained, states)
    second = contract_normal_operators(contact.second_generators, states)
    for axis, c in enumerate(cc):
        cr, co, sc = split(c)
        expected = bare[axis]+comm(ar, sc)+comm(cr, sa)+.5*(comm(ao, sc)+comm(co, sa))
        np.testing.assert_allclose(actual[axis][np.ix_(low, low)], expected[np.ix_(low, low)], atol=3e-13)
        np.testing.assert_allclose(retained[axis], np.where(mask, 0, actual[axis]), atol=1e-13)
        np.testing.assert_allclose(second[axis]+second[axis].conj().T, 0, atol=1e-13)
        np.testing.assert_allclose(actual[axis]+gap*second[axis], retained[axis], atol=1e-12)
    assert max(np.max(abs(r)) for r in retained) > 1e-8  # real 2:1 resonant H31 survives
    rotor = h31_coupling_matrix(contact, [(0, 0), (2, 0), (0, 1)], 2)
    assert rotor.shape == (15, 15)
    np.testing.assert_allclose(rotor, rotor.conj().T, atol=1e-13)


@pytest.mark.parametrize('curved', [False, True])
def test_taylor_amplitude_against_exact_hamiltonian_with_cubic_or_better_remainder(curved):
    # Independent large oscillator matrices and exact eigenvectors; the code's
    # finite virtual closure is not used to build the reference Hamiltonian.
    o = operators(curved); size = 12
    q, p = dense_oscillators(1, size); q = q[0]; p = p[0]; eye = np.eye(size)
    w, f3, f4, mu, z, d = model()
    al = np.array(angular_momentum_operators(1)); au = np.array(angular_momentum_operators(2))
    phi = body_fixed_direction_cosines(1, 2)
    g0, g1, g2 = rectilinear_watson_metric_jets(w, mu, z)
    if curved:
        g1[0, 0, 0] += .6; g2[0, 0, 0, 0] += .08
        g2[0, 1:] += .02; g2[1:, 0] = g2[0, 1:]
    h30 = f3.item()/6*q@q@q+g1[0, 0, 0]/2*p@q@p
    h40 = f4.item()/24*q@q@q@q+g2[0, 0, 0, 0]/4*p@q@q@p+(.07 if curved else -np.trace(mu[0])/8)*eye
    v0 = np.diag((np.arange(size)+.5)*w[0])
    hs = []
    for a in (al, au):
        nr = a.shape[1]
        h0 = np.kron(v0, np.eye(nr))
        h1 = np.kron(h30, np.eye(nr)); h2 = np.kron(h40, np.eye(nr))
        for i in range(3):
            h1 += np.kron(g1[0, 1+i, 0]/2*(p@q+q@p), a[i])
            h2 += np.kron(g2[0, 1+i, 0, 0]/4*(p@q@q+q@q@p), a[i])
            for j in range(3):
                h0 = h0+np.kron(g0[1+i, 1+j]/2*eye, a[i]@a[j])
                h1 += np.kron(g1[1+i, 1+j, 0]/2*q, a[i]@a[j])
                h2 += np.kron(g2[1+i, 1+j, 0, 0]/4*q@q, a[i]@a[j])
        hs.append((h0, h1, h2))
    dip = [sum((np.kron(d[0][a]*eye+d[1][a, 0]*q, phi[a]) for a in range(3))),
           sum((np.kron(d[2][a, 0, 0]/2*q@q, phi[a]) for a in range(3))),
           sum((np.kron(d[3][a, 0, 0, 0]/6*q@q@q, phi[a]) for a in range(3)))]
    r = fundamental_taylor_dipole_orders(o, 0, al, au, phi)
    errors = []
    for eps in (.3, .15):
        waves = []
        for target, (h0, h1, h2), a in zip((0, 1), hs, (al, au)):
            nr = a.shape[1]
            _, vec = np.linalg.eigh(h0+eps*h1+eps**2*h2)
            vec = vec[:, target*nr:(target+1)*nr]
            unitary, _ = polar(vec[target*nr:(target+1)*nr])
            waves.append(vec@unitary.conj().T)
        exact = waves[0].conj().T@(dip[0]+eps*dip[1]+eps**2*dip[2])@waves[1]
        approx = r.zeroth+eps*r.first+eps**2*r.second
        errors.append(float(np.linalg.norm(exact-approx)))
    # Parity cancels most cubic terms for this one-mode fixture, giving
    # quartic convergence; no error larger than the cubic remainder is allowed.
    assert 6 < errors[0]/errors[1] < 18, errors
    assert errors[0] < 2e-8


def test_rectilinear_limit_and_lock_lines():
    w, f3, f4, mu, z, d = model()
    a = rectilinear_watson_operators(w, f3, f4, mu, z, d, coordinate_id='same', provenance='same field')
    b = curvilinear_normal_operators(w, f3, f4, rectilinear_watson_metric_jets(w, mu, z), d,
        podolsky_cm=-np.trace(mu[0])/8, coordinate_id='same', provenance='same field')
    al = np.array(angular_momentum_operators(1)); au = np.array(angular_momentum_operators(2))
    phi = body_fixed_direction_cosines(1, 2)
    ra = fundamental_taylor_dipole_orders(a, 0, al, au, phi)
    rb = fundamental_taylor_dipole_orders(b, 0, al, au, phi)
    for name in ('zeroth', 'first', 'second', 'lower_hamiltonian_cm', 'upper_hamiltonian_cm'):
        np.testing.assert_allclose(getattr(ra, name), getattr(rb, name), atol=1e-13)
    rows = fundamental_taylor_rovibrational_lines(a, 0, j_values=range(3))
    assert rows and all(r['coordinate_kind'] == 'rectilinear-watson' for r in rows)
    assert all(r['line_strength_D2'] >= 0 for r in rows)


def test_stage_resonance_closure_and_resource_guards():
    o = operators(True)
    args = (np.array(angular_momentum_operators(0)), np.array(angular_momentum_operators(1)),
            body_fixed_direction_cosines(0, 1))
    with pytest.raises(TypeError, match='bare'):
        fundamental_taylor_dipole_orders(h31_contact(o), 0, *args)
    with pytest.raises(ValueError, match='closure'):
        fundamental_taylor_dipole_orders(o, 0, *args, occupations=[(0,), (1,)])
    with pytest.raises(MemoryError):
        fundamental_taylor_basis(o, 0, maximum_states=2)
    with pytest.raises(MemoryError):
        fundamental_taylor_dipole_orders(o, 0, *args, maximum_bytes=100)
    with pytest.raises(ValueError, match='mixing'):
        fundamental_taylor_dipole_orders(o, 0, *args, maximum_first_order_mixing=1e-12)
    with pytest.raises(MemoryError):
        h31_contact(operators(True, 2), maximum_contractions=1)
    poly = ladder_polynomial_from_qp(1, [(1, (('q', 0),))], coordinate_id=o.coordinate_id)
    with pytest.raises(ValueError, match='constant'):
        replace(o, rotational_orders=((poly, *o.rotational_orders[0][1:]), *o.rotational_orders[1:]))
    resonant = replace(operators(False, 2), frequencies_cm=np.array([820., 820.]))
    with pytest.raises(ValueError, match='resonant'):
        fundamental_taylor_dipole_orders(resonant, 0, *args)


def test_nonlinear_coordinate_pullback_preserves_hw_through_retained_order():
    # Q=q+eps*a*q^2/2+eps^2*b*q^3/6, applied to the same physical
    # Hamiltonian and dipole. All jets below follow independently by the
    # chain rule and flat-measure wavefunction pullback, not the factory.
    a, b = .013, -.0007
    w, f3, f4, mu, z, d = model()
    # Scalar rotational blocks keep the same canonical retained-space gauge
    # under the point transformation; no additional intrablock rotation.
    mu = (.8*np.eye(3), .013*np.eye(3)[..., None], .001*np.eye(3)[..., None, None])
    reference = rectilinear_watson_operators(w, f3, f4, mu, z, d,
        coordinate_id='Q', provenance='same physical fixture before point transformation')
    g0, g1, g2 = rectilinear_watson_metric_jets(w, mu, z)
    g1[0, 0, 0] = -2*w[0]*a
    g2[0, 0, 0, 0] = w[0]*(6*a*a-2*b)
    g2[1:, 1:, 0, 0] += a*mu[1][:, :, 0]
    pulled = curvilinear_normal_operators(w, f3+3*w[0]*a,
        f4+6*a*f3+w[0]*(3*a*a+4*b), (g0, g1, g2),
        (d[0], d[1], d[2]+a*d[1][:, :, None],
         d[3]+3*a*d[2][:, :, :, None]+b*d[1][:, :, None, None]),
        podolsky_cm=-np.trace(mu[0])/8+w[0]*(b/4-5*a*a/8),
        coordinate_id='q', provenance='exact polynomial point-map jets; flat-measure correction included')
    for j, u in ((0, 1), (1, 1), (1, 2)):
        args = (np.array(angular_momentum_operators(j)), np.array(angular_momentum_operators(u)),
                body_fixed_direction_cosines(j, u))
        left = fundamental_taylor_dipole_orders(reference, 0, *args)
        right = fundamental_taylor_dipole_orders(pulled, 0, *args)
        for name in ('zeroth', 'first', 'second'):
            np.testing.assert_allclose(getattr(left, name), getattr(right, name), atol=3e-13)
        for name in ('lower_hamiltonian_orders_cm', 'upper_hamiltonian_orders_cm'):
            for x, y in zip(getattr(left, name), getattr(right, name)):
                np.testing.assert_allclose(x, y, atol=4e-12)


def test_taylor_coriolis_h31_and_anharmonicity_together():
    # Two nonresonant modes test C21, bare C31, pi*mu*pi and mechanical
    # anharmonicity together against independent dense q/p products.
    w, f3, f4, mu, z, d = model(2); w = np.array([820., 1310.])
    o = rectilinear_watson_operators(w, f3, f4, mu, z, d,
        coordinate_id='two-mode dense check', provenance='synthetic nonresonant Watson field')
    g0, g1, g2 = rectilinear_watson_metric_jets(w, mu, z)
    size = 7; q, p = dense_oscillators(2, size); eye = np.eye(size**2, dtype=complex)
    h30 = sum((f3[i, j, k]/6*q[i]@q[j]@q[k] for i, j, k in product(range(2), repeat=3)), np.zeros_like(eye))
    h40 = -np.trace(mu[0])/8*eye
    for i, j, k, l in product(range(2), repeat=4):
        h40 += f4[i, j, k, l]/24*q[i]@q[j]@q[k]@q[l]+g2[i, j, k, l]/4*p[i]@q[k]@q[l]@p[j]
    states = np.array(list(product(range(size), repeat=2)))
    h20 = np.diag((states+.5)@w)
    al = np.array(angular_momentum_operators(0)); au = np.array(angular_momentum_operators(1))
    phi = body_fixed_direction_cosines(0, 1)
    hs = []
    for angular in (al, au):
        nr = angular.shape[1]; h0 = np.kron(h20, np.eye(nr)).astype(complex)
        h1 = np.kron(h30, np.eye(nr)); h2 = np.kron(h40, np.eye(nr))
        for a in range(3):
            for i, k in product(range(2), repeat=2):
                h1 += np.kron(g1[i, 2+a, k]/2*(p[i]@q[k]+q[k]@p[i]), angular[a])
                for l in range(2):
                    h2 += np.kron(g2[i, 2+a, k, l]/4*(p[i]@q[k]@q[l]+q[k]@q[l]@p[i]), angular[a])
            for b in range(3):
                h0 += np.kron(g0[2+a, 2+b]/2*eye, angular[a]@angular[b])
                for k in range(2):
                    h1 += np.kron(g1[2+a, 2+b, k]/2*q[k], angular[a]@angular[b])
                    for l in range(2):
                        h2 += np.kron(g2[2+a, 2+b, k, l]/4*q[k]@q[l], angular[a]@angular[b])
        hs.append((h0, h1, h2))
    dip = []
    for order in range(3):
        result = np.zeros((size**2, size**2*3), complex)
        for a in range(3):
            if order == 0:
                dd = d[0][a]*eye+sum((d[1][a, i]*q[i] for i in range(2)), np.zeros_like(eye))
            elif order == 1:
                dd = sum((d[2][a, i, j]/2*q[i]@q[j] for i, j in product(range(2), repeat=2)), np.zeros_like(eye))
            else:
                dd = sum((d[3][a, i, j, k]/6*q[i]@q[j]@q[k] for i, j, k in product(range(2), repeat=3)), np.zeros_like(eye))
            result += np.kron(dd, phi[a])
        dip.append(result)
    r = fundamental_taylor_dipole_orders(o, 0, al, au, phi)
    errors = []
    for eps in (.4, .2):
        waves = []
        for target, (h0, h1, h2), angular in zip((0, size), hs, (al, au)):
            nr = angular.shape[1]
            _, vec = np.linalg.eigh(h0+eps*h1+eps**2*h2)
            # Energies are sorted by physical frequency, not lexicographic
            # oscillator row. Locate the ground/lowest fundamental subspace.
            vec = vec[:, :nr] if target == 0 else vec[:, nr:2*nr]
            unitary, _ = polar(vec[target*nr:(target+1)*nr])
            waves.append(vec@unitary.conj().T)
        exact = waves[0].conj().T@(dip[0]+eps*dip[1]+eps**2*dip[2])@waves[1]
        errors.append(np.linalg.norm(exact-(r.zeroth+eps*r.first+eps**2*r.second)))
    assert errors[0] < 1e-6
    assert 6 < errors[0]/errors[1] < 18, errors
