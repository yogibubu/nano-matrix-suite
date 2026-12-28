"""Coordinate and interaction-truncation audits; no electronic-structure jobs.

Exactly specified synthetic curved valleys, not reproductions of a Clary paper.
q0=x, qi=yi-ai*x**2 has unit Jacobian. The same physical Hamiltonian has
V=-lambda*x**2/2 + sum(omega_i*(yi-ai*x**2)**2/2), T=sum(w_i*pi**2/2).
In the internal chart V is quadratic, while G is quadratic in x. Both Taylor
Hamiltonians are exact polynomials. QNF itself remains fourth order.
"""
from pathlib import Path
from itertools import permutations, product
import hashlib
import json
import sys
import time

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigvals
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(p) for p in sorted((ROOT / 'packages').glob('*/src'))]
from matrix_trinity.transition_state import (
    TransitionStateField, solve_transition_state_normal_form,
    transition_state_channel_matrix, transition_state_transmission,
)
from matrix_kinetics.rates import HC_OVER_KB_CM_K, C_CM_S


def valley(lam=100., frequencies=(500., 900.), bends=(.12, .08), chart='rectilinear',
           active=None, omit_metric=False, residual_cubic=0.):
    """Freeze only mixed interactions involving inactive modes; keep H2 intact.

    Pure reactive quartics are retained. This is an explicit interaction cutoff,
    not a claim to implement the particular reduced-dimensional recipe of Clary.
    """
    w = np.array([-lam, *frequencies]); n = len(w)
    c = np.zeros((n,) * 3); d = np.zeros((n,) * 4)
    g1 = np.zeros_like(c); g2 = np.zeros_like(d)
    if chart == 'rectilinear':
        for j, (omega, a) in enumerate(zip(frequencies, bends, strict=True), 1):
            for key in set(permutations((0, 0, j))):
                c[key] = -2 * omega * a
        d[0, 0, 0, 0] = 12 * np.dot(frequencies, np.square(bends))
    elif chart == 'curvilinear':
        for i, a in enumerate(bends, 1):
            g1[0, i, 0] = g1[i, 0, 0] = -2 * lam * a
            for j, b in enumerate(bends, 1):
                g2[i, j, 0, 0] = 8 * lam * a * b
    else:
        raise ValueError(chart)
    # Genuine residual potential coupling c*x*v1**2/2 in both representations.
    # Cartesian expansion adds -c*a1*x**3*y1 at order four (higher terms ignored
    # only beyond the declared QNF order).
    for key in set(permutations((0, 1, 1))):
        c[key] += residual_cubic
    if chart == 'rectilinear':
        for key in set(permutations((0, 0, 0, 1))):
            d[key] += -6 * residual_cubic * bends[0]
    if active is not None:
        kept = {0, *(i + 1 for i in active)}
        for tensor in (c, d, g1, g2):
            for key in np.ndindex(tensor.shape):
                if not set(key) <= kept:
                    tensor[key] = 0.
    if omit_metric:
        g1[:] = 0.; g2[:] = 0.
    return TransitionStateField(w, c, d, g1, g2, barrier_energy_cm=3000., basis_id=chart)


def solve(**kwargs):
    return solve_transition_state_normal_form(valley(**kwargs))


def coefficients(nf, occupation):
    basis = np.asarray([occupation], int).reshape(1, -1)
    v = [transition_state_channel_matrix(nf, I, basis)[0, 0].real for I in (-1., 0., 1.)]
    return np.array([v[1], (v[2] - v[0]) / 2, (v[2] + v[0]) / 2 - v[1]])


def channel_flux(nf, occupations, temperature, limit=.7):
    beta = HC_OVER_KB_CM_K / temperature
    answer = 0.
    for occupation in occupations:
        A, B, C = coefficients(nf, occupation)
        if min(B - 2 * C * limit, B + 2 * C * limit) <= 0:
            raise ValueError('nonmonotone branch')
        answer += quad(lambda I: (B + 2 * C * I) * expit(2 * np.pi * I)
                       * np.exp(-beta * (A + B * I + C * I * I)),
                       -limit, limit, epsabs=1e-28, epsrel=2e-11)[0]
    return answer * C_CM_S


def probability_curve(nf, occupations, energies):
    # Saturate only the *declared* local window, identically for all models.
    # This helper is a diagnostic finite-window curve, not global scattering.
    values = []
    for E in energies:
        total = 0.
        for occupation in occupations:
            basis = np.asarray([occupation], int).reshape(1, -1)
            A, B, C = coefficients(nf, occupation)
            low, high = A - 2 * B + 4 * C, A + 2 * B + 4 * C
            if E < low:
                total += 0.
            elif E > high:
                total += 1.
            else:
                total += transition_state_transmission(nf, float(E), basis,
                    action_interval=(-2., 2.))['cumulative_probability']
        values.append(total)
    return np.array(values)


def independent_complex_reference(lam, omega, bend, dim, nb=0):
    """Independent outgoing complex rotation and dense matrix diagonalization.

    Only the rectilinear physical operator is assembled; no production q/p
    compiler, Weyl algebra, or QNF coefficients enter these matrices.
    """
    lower = np.diag(np.sqrt(np.arange(1, dim)), 1)
    q = (lower + lower.T) / np.sqrt(2)
    identity = np.eye(dim)
    y = np.kron(identity, q)
    # Form powers before projection of operator products, avoiding edge artifacts.
    x2 = np.kron(q @ q, identity) * 1j
    x4 = np.kron(q @ q @ q @ q, identity) * -1
    h0 = np.diag([3000 - 1j * lam * (r + .5) + omega * (b + .5)
                  for r in range(dim) for b in range(dim)])
    h = h0 - omega * bend * (x2 @ y) + .5 * omega * bend**2 * x4
    expected = 3000 + omega * (nb + .5) - .5j * lam
    spectrum = eigvals(h, check_finite=False)
    exact = spectrum[np.argmin(abs(spectrum - expected))]
    # Independent second-order Rayleigh-Schrödinger sum, bilinear products.
    v3 = -omega * bend * (x2 @ y); v4 = .5 * omega * bend**2 * x4
    k = nb; diagonal = h0.diagonal()
    pt = diagonal[k] + v4[k, k] + sum(v3[k, j] * v3[j, k] / (diagonal[k] - diagonal[j])
                                          for j in range(dim**2) if j != k)
    return exact, pt


def main():
    started = time.time(); result = {'synthetic_models': True, 'paper_reproduction': False}
    equivalence = []
    for lam in (50., 100., 400.):
        for frequencies in ((500.,), (500., 900.), (400., 800., 1100.)):
            bends = tuple(.12 / (i + 1) for i in range(len(frequencies)))
            rect = solve(lam=lam, frequencies=frequencies, bends=bends)
            curv = solve(lam=lam, frequencies=frequencies, bends=bends, chart='curvilinear')
            bath = list(product(range(3), repeat=len(frequencies)))
            error = max(abs(coefficients(rect, occ) - coefficients(curv, occ)).max() for occ in bath)
            assert error < 2e-9
            equivalence.append(dict(lam=lam, frequencies=frequencies, coefficient_error_cm=error))
    result['full_coordinate_equivalence'] = equivalence
    reductions = []
    frequencies = (500., 900., 1300.); bends = (.12, .08, .05)
    bath = [occ for occ in product(range(4), repeat=3) if sum(occ) <= 3]
    for lam in (50., 100., 400., 1200.):
        ref = solve(lam=lam, frequencies=frequencies, bends=bends)
        energies = 3000 + sum(frequencies) / 2 + np.linspace(-70., 70., 29)
        pref = probability_curve(ref, [(0, 0, 0)], energies)
        rates = np.array([channel_flux(ref, bath, T) for T in (100., 300., 600.)])
        for chart in ('rectilinear', 'curvilinear'):
            for count in range(4):
                nf = solve(lam=lam, frequencies=frequencies, bends=bends, chart=chart,
                           active=tuple(range(count)))
                p = probability_curve(nf, [(0, 0, 0)], energies)
                flux = np.array([channel_flux(nf, bath, T) for T in (100., 300., 600.)])
                reductions.append(dict(lam=lam, chart=chart, active_transverse_modes=count,
                    max_probability_absolute_error=float(max(abs(p - pref))),
                    relative_flux_error=(flux / rates - 1).tolist(),
                    full_flux_s1=rates.tolist(), reduced_flux_s1=flux.tolist()))
    result['interaction_reduction'] = reductions
    residuals = []
    for residual in (0., 5., 20., 80.):
        kwargs = dict(frequencies=(500., 900.), bends=(.12, .08), residual_cubic=residual)
        ref = solve(**kwargs)
        bath2 = [occ for occ in product(range(4), repeat=2) if sum(occ) <= 3]
        reference_flux = np.array([channel_flux(ref, bath2, T) for T in (100., 300., 600.)])
        for chart in ('rectilinear', 'curvilinear'):
            for count in (0, 1, 2):
                nf = solve(**kwargs, chart=chart, active=tuple(range(count)))
                flux = np.array([channel_flux(nf, bath2, T) for T in (100., 300., 600.)])
                residuals.append(dict(residual_cubic_cm=residual, chart=chart,
                    active_transverse_modes=count, relative_flux_error=(flux/reference_flux-1).tolist()))
    result['genuine_residual_potential_couplings'] = residuals
    # CRPs of ten declared channels, with explicitly diagnostic saturation
    # outside the finite action support. Never interpreted as exact scattering.
    crps = []
    bath3 = [occ for occ in product(range(3), repeat=3) if sum(occ) <= 2]
    for lam in (100., 1200.):
        kwargs = dict(lam=lam, frequencies=frequencies, bends=bends)
        ref = solve(**kwargs)
        energies = np.linspace(4200., 7100., 101)
        reference = probability_curve(ref, bath3, energies)
        entries = []
        for chart in ('rectilinear', 'curvilinear'):
            for count in (0, 1, 2, 3):
                nf = solve(**kwargs, chart=chart, active=tuple(range(count)))
                actual = probability_curve(nf, bath3, energies)
                entries.append(dict(chart=chart, active_transverse_modes=count,
                    cumulative_probability=actual.tolist(),
                    max_absolute_error=float(max(abs(actual-reference)))))
        crps.append(dict(lam=lam, energy_cm=energies.tolist(),
            occupations=bath3, reference=reference.tolist(), reduced=entries))
    result['finite_channel_crp'] = crps
    quantum = []
    for bend in (.12, .06, .03):
        nf = solve(frequencies=(500.,), bends=(bend,))
        A, B, C = coefficients(nf, (0,)); I = -.5j
        predicted = A + B * I + C * I**2
        values = [independent_complex_reference(100., 500., bend, dim) for dim in (12, 18)]
        exact, pt = values[-1]
        assert abs(predicted - pt) < 2e-9
        assert abs(values[0][0] - exact) < 1e-6
        quantum.append(dict(bend=bend, qnf_resonance=[predicted.real, predicted.imag],
            direct_resonance=[exact.real, exact.imag],
            qnf_absolute_error_cm=float(abs(predicted - exact)),
            rspt_difference_cm=float(abs(predicted - pt)),
            basis_12_18_difference_cm=float(abs(values[0][0] - exact))))
    result['independent_quantum_resonances'] = quantum
    result['quantum_error_reduction_factors'] = [quantum[i]['qnf_absolute_error_cm'] /
        quantum[i+1]['qnf_absolute_error_cm'] for i in range(2)]
    assert all(12 < ratio < 20 for ratio in result['quantum_error_reduction_factors'])
    result['sct_coordinate_definition_boundary'] = dict(
        chart='x=u+0.3*v**2,y=v', gradient_hartree=[.0002, 0.],
        cartesian_transverse_hessian_hartree=.0005,
        curved_surface_partial_hessian_hartree=.00062,
        implemented_transverse_hessian='Levi-Civita covariant, Cartesian-equivalent',
        curved_surface_to_implemented_frequency_ratio=float(np.sqrt(.00062/.0005)),
        truhlar_curvilinear_dividing_surface_modes_qualified=False)
    sources = ['packages/matrix-trinity/src/matrix_trinity/transition_state.py',
        'packages/matrix-trinity/src/matrix_trinity/curvilinear_vpt2.py',
        'packages/matrix-kinetics/src/matrix_kinetics/advanced_tunneling.py']
    sources += ['packages/matrix-gf/src/matrix_gf/tunneling_path.py']
    result['source_sha256'] = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in sources}
    result['conventions'] = dict(action_window=[-.7, .7], reactant_partition=1,
        flux_is_absolute_molecular_rate=False, temperatures_K=[100, 300, 600],
        bath_total_quanta=3, transmission_channels='ground only',
        reduction='discard mixed interaction monomials touching inactive modes; keep harmonic spectators')
    result['seconds'] = time.time() - started
    output = Path(__file__).with_name('results.json')
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(output), 'seconds': result['seconds'],
                     'quantum_error_reduction_factors': result['quantum_error_reduction_factors']}))


if __name__ == '__main__':
    main()
