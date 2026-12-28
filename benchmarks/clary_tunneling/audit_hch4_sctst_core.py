"""Independent complex-scaled RSPT audit of the frozen SCTST saddle core.

This is finite ladder algebra, not wavepacket or channel propagation. It uses
neither the Weyl normal-form algebra nor its canonical-term builders. The
frozen real force tensors are contracted directly, with factorials and
ordered kinetic factors made explicit. No PES or electronic call is made.
"""
from itertools import combinations_with_replacement
from math import factorial, prod
import hashlib
import json
import pickle

import numpy as np

from qualify_pas_hch4 import ROOT, REPORT, serial


REFERENCE = ROOT / 'tmp/pdfs/clary_benchmarks/hch4_pas/reference_9687c36ff8034ee2875cb54e5ec3c8e9b4953c2199e6d4b87c0bc5b0a4ea9011.pickle'
CARTESIAN = REFERENCE.parent / 'cartesian_current_diagnostic.pickle'


def ordered_terms(field, degree):
    """V3=f_ijk q_i q_j q_k/6; V4=f_ijkl q_i q_j q_k q_l/24.

    K3=G_ij,k p_i q_k p_j/2 and K4=G_ij,kl p_i q_k q_l p_j/4.
    Unique potential indices carry inverse multiplicity factorials; metric
    derivatives are summed over all ordered tensor indices instead.
    """
    if degree not in (3, 4):
        raise ValueError('degree must be three or four')
    force = field.cubic_cm if degree == 3 else field.quartic_cm
    metric = field.metric_first_cm if degree == 3 else field.metric_second_cm
    terms = []
    for indices in combinations_with_replacement(range(len(force)), degree):
        coefficient = force[indices] / prod(factorial(indices.count(i)) for i in set(indices))
        if coefficient:
            terms.append((tuple(('q', i) for i in indices), coefficient))
    for indices in zip(*np.nonzero(metric)):
        i, j, *rest = indices
        operators = (('p', i), *(('q', k) for k in rest), ('p', j))
        terms.append((operators, metric[indices] / (2 if degree == 3 else 4)))
    return terms


def apply_ladder(state, operators, reaction_mode):
    """Outgoing rotation q_r=exp(i*pi/4)q, p_r=exp(-i*pi/4)p.

    Basis padding is unnecessary: every intermediate nonnegative occupation
    reached by the complete monomial is retained, including virtual states
    outside the target occupations. The product acts right to left.
    """
    values = {tuple(state): 1. + 0j}
    for kind, mode in reversed(operators):
        result = {}
        phase = np.exp((1j if kind == 'q' else -1j) * np.pi / 4) if mode == reaction_mode else 1.
        for source, coefficient in values.items():
            for delta in (-1, 1):
                factor = np.sqrt(source[mode] if delta == -1 else source[mode] + 1) / np.sqrt(2)
                if not factor:
                    continue
                if kind == 'p':
                    factor *= -1j if delta == -1 else 1j
                target = list(source)
                target[mode] += delta
                target = tuple(target)
                result[target] = result.get(target, 0j) + coefficient * phase * factor
        values = result
    return values


def complex_scaled_corrections(field, state):
    """Return H2, <V4+K4>, and sum V3[n,m]*V3[m,n]/(E[n]-E[m]).

    The complex-scaled Hamiltonian is transpose symmetric, so the numerator
    is a bilinear square, NOT an absolute square. Exact stable degeneracies
    with nonzero coupling are rejected rather than silently discarded. The
    constant scalar and electronic barrier are real and cannot affect B.
    """
    state = np.asarray(state)
    n = len(field.signed_frequencies_cm)
    if state.shape != (n,) or state.dtype.kind not in 'iu' or np.any(state < 0):
        raise ValueError('one nonnegative integer occupation per mode required')
    reaction = field.reaction_mode
    frequencies = np.array(field.signed_frequencies_cm, complex)
    frequencies[reaction] = -1j * abs(frequencies[reaction])
    cubic = {}
    for operators, coefficient in ordered_terms(field, 3):
        for target, value in apply_ladder(state, operators, reaction).items():
            cubic[target] = cubic.get(target, 0j) + coefficient * value
    second = 0j
    for target, coupling in cubic.items():
        gap = (state - np.asarray(target)) @ frequencies
        if abs(gap) <= 1e-10:
            if abs(coupling) > 1e-10:
                raise ValueError('degenerate RSPT requires a resonant block')
            continue
        second += coupling * coupling / gap
    fourth = sum(coefficient * apply_ladder(state, operators, reaction).get(tuple(state), 0j)
                 for operators, coefficient in ordered_terms(field, 4))
    return np.array([(state + .5) @ frequencies, fourth, second])


def audit_form(form):
    from matrix_trinity.transition_state import _action_polynomial_matrices
    reaction = form.field.reaction_mode
    stable = [i for i in range(len(form.field.signed_frequencies_cm)) if i != reaction]
    rows = []
    for quanta in (0, 1, 2):
        bath = np.zeros(len(stable), int)
        bath[7] = quanta
        state = np.zeros(len(stable) + 1, int)
        state[stable] = bath
        # Im E(n_r) = -B*(n_r+1/2) for a real order-four saddle NF.
        # Repeat at two resonance indices to test this independently.
        estimates = []
        for resonance_index in (0, 1):
            state[reaction] = resonance_index
            corrections = complex_scaled_corrections(form.field, state)
            estimates.append(-corrections.imag / (resonance_index + .5))
        _, b, _ = _action_polynomial_matrices(form, (tuple(bath),), form.polynomial)
        slope = float(b[0, 0].real)
        rows.append(dict(bath_occupations=bath, reactive_resonance_indices=[0, 1],
            harmonic_slope_cm=estimates[0][0], direct_quartic_slope_cm=estimates[0][1],
            second_order_cubic_slope_cm=estimates[0][2],
            independent_slope_cm=float(sum(estimates[0])), normal_form_slope_cm=slope,
            absolute_slope_residual_cm=float(abs(sum(estimates[0]) - slope)),
            resonance_index_slope_change_cm=float(np.max(abs(estimates[0] - estimates[1])))))
    return rows


def run():
    result = dict(schema='matrix.hch4.sctst_core_audit.v1',
        allowed_models=['SCTST+Wagner', 'SCTST+SCT'],
        multidimensional_propagation_allowed=False,
        new_electronic_jobs=0, new_PES_evaluations=0,
        method='independent complex-scaled ladder RSPT through V4 and V3 squared',
        units='cm^-1; dimensionless q,p with hbar=1',
        coordinate_controls={}, complete_molecular_rates_produced=False,
        references=[
            dict(doi='10.1016/0009-2614(90)87217-F', role='saddle anharmonic constants and SCTST'),
            dict(doi='10.1016/0009-2614(93)90071-8', role='direct canonical formulation; inversion avoidance is not a new force field'),
            dict(doi='10.1016/j.cplett.2010.09.015', role='practical SCTST implementation'),
            dict(doi='10.1021/jp409720s', role='Wagner deep-tunneling continuation')])
    for label, path in [('internal', REFERENCE), ('cartesian', CARTESIAN)]:
        payload = path.read_bytes()
        form = pickle.loads(payload)
        result['coordinate_controls'][label] = dict(
            source=str(path.relative_to(ROOT)), source_sha256=hashlib.sha256(payload).hexdigest(),
            basis_id=form.field.basis_id, rows=audit_form(form))
    rows = [r for control in result['coordinate_controls'].values() for r in control['rows']]
    maximum = max(max(r['absolute_slope_residual_cm'], r['resonance_index_slope_change_cm']) for r in rows)
    result.update(independent_algebra_passed=maximum < 1e-8,
        maximum_independent_residual_cm=maximum,
        local_core_excited_domain_qualified=False,
        conclusion='The negative excited-channel slope is independently reproduced in the supplied local field. Neither abs(B), channel deletion nor canonical integration alone qualifies that core. This does not imply that multidimensional propagation is required. Both requested continuations still require admissible SCTST input.',
        full_rate_status='NOT QUALIFIED; no complete H+CH4 constants claimed')
    target = REPORT / 'hch4_sctst_core_audit.json'
    target.write_text(json.dumps(serial(result), indent=2, allow_nan=False) + '\n')
    print(json.dumps(serial(result), indent=2))
    if not result['independent_algebra_passed']:
        raise AssertionError('independent RSPT and normal form disagree')
    return result


if __name__ == '__main__':
    run()
