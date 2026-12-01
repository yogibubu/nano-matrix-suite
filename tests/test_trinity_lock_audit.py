"""Independent boundary and operator regressions from the TRINITY/LOCK audit."""
from dataclasses import replace
import json

import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss, hermval
from scipy.special import factorial

from matrix_pdvci import harmonic_mode, DressedSelectionSettings
from matrix_rovib.adaptive_solver import EigenproblemBlock, solve_eigenproblem
from matrix_rovib.checkpoint import run_checkpointed_blocks
from matrix_vpt2_vci.hdcpt2 import _hybrid_cubic_term


@pytest.mark.parametrize('size', [1, 2, 4])
def test_harmonic_powers_are_projected_after_multiplication(size):
    mode = harmonic_mode(100., label='q', active_size=1, virtual_size=size)
    x, w = hermgauss(24)
    functions = np.array([hermval(x, [0]*n + [1]) /
                         np.sqrt(2.**n * factorial(n) * np.sqrt(np.pi))
                         for n in range(size)])
    for degree in range(1, 7):
        reference = (functions * (w * x**degree)) @ functions.T
        np.testing.assert_allclose(mode.operators[f'q{degree}'], reference, atol=2.e-12)
    # p q^k p matrix elements as the integral of derivatives, independently
    # of the oscillator ladder implementation.
    derivatives = []
    for n in range(size):
        h = hermval(x, [0]*n + [1])
        dh = 0 if n == 0 else 2*n*hermval(x, [0]*(n-1) + [1])
        derivatives.append((dh-x*h) / np.sqrt(2.**n*factorial(n)*np.sqrt(np.pi)))
    derivatives = np.asarray(derivatives)
    for degree in range(1, 7):
        reference = (derivatives * (w*x**degree)) @ derivatives.T
        np.testing.assert_allclose(mode.operators[f'p_q{degree}_p'], reference, atol=3.e-11)


def test_harmonic_operators_do_not_change_when_the_saved_space_grows():
    small = harmonic_mode(100., label='q', active_size=1, virtual_size=2)
    large = harmonic_mode(100., label='q', active_size=1, virtual_size=9)
    for name in small.operators:
        np.testing.assert_allclose(small.operators[name], large.operators[name][:2, :2])


@pytest.mark.parametrize('name,value', [
    ('roots', 1.5), ('workers', True), ('promotion_batch', np.inf),
    ('energy_score_threshold_cm', np.nan), ('energy_convergence_cm', np.inf),
    ('wavefunction_weight_threshold', np.nan), ('denominator_floor_cm', np.nan),
])
def test_dressed_controls_reject_nonfinite_and_fractional_inputs(name, value):
    with pytest.raises(ValueError):
        replace(DressedSelectionSettings(), **{name: value}).validate()


@pytest.mark.parametrize('coupling,gap', [(1.e200, 1.e200), (1.e-200, 1.e-200), (1., 1.e-300)])
def test_scalar_hdc_shift_does_not_square_before_scaling(coupling, gap):
    shift = _hybrid_cubic_term(coupling, gap, 1., 5.e5)
    assert np.isfinite(shift) and shift > 0
    assert _hybrid_cubic_term(coupling, -gap, 1., 5.e5) == -shift


@pytest.mark.parametrize('matrix', [np.array([[1., 1.], [0., 2.]]),
                                    np.array([[np.nan, 0.], [0., 1.]])])
def test_lock_rejects_nonhermitian_or_nonfinite_dense_matrices(matrix):
    with pytest.raises(ValueError, match='Hermitian|finite'):
        EigenproblemBlock('bad', 2, 2, matrix=matrix)


def test_lock_does_not_symmetrize_an_invalid_matrix_free_action():
    matrix = np.array([[1., 2.], [0., 3.]])
    block = EigenproblemBlock('bad-action', 2, 2, matvec=lambda x: matrix@x)
    with pytest.raises(ValueError, match='Hermitian'):
        solve_eigenproblem(block)


@pytest.mark.parametrize('record', [{'a': [1.]}, {'unknown': {}}, {'a': {'energy': float('nan')}}])
def test_lock_checkpoint_rejects_invalid_completed_records(tmp_path, record):
    path = tmp_path/'blocks.json'
    run_checkpointed_blocks(['a'], lambda key: {'energy': 1.}, input_contract={}, checkpoint=path)
    payload = json.loads(path.read_text()); payload['completed'] = record
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        run_checkpointed_blocks(['a'], lambda key: pytest.fail('invalid resume ran'),
                                input_contract={}, checkpoint=path)


def test_isotope_dispatch_is_owned_by_trinity_with_gui_compatibility():
    from matrix_core import load_keymaker_protocol_library
    from matrix_gui.isotope_acquisition import acquire_isotope_deltabvib
    from matrix_trinity.isotope_acquisition import acquire_isotope_deltabvib as native
    manifest = load_keymaker_protocol_library().resolve('trinity-isotope-deltabvib-acquisition.v1')
    assert acquire_isotope_deltabvib is native
    assert manifest.owner_api == native.__module__


@pytest.mark.parametrize('solver', ['selected', 'grouped', 'mcscf'])
def test_all_dressed_solvers_reject_nonhermitian_hamiltonians(solver):
    from matrix_pdvci import (ProductOperator, ProductTerm, solve_dressed_selected_vci,
                             solve_grouped_selected_vci, state_averaged_mcscf)
    mode = harmonic_mode(100., label='q', active_size=2, virtual_size=3)
    # i*q is anti-Hermitian; eigh must not silently discard its upper triangle.
    h = ProductOperator((mode, mode), (ProductTerm(1j, ((0, 'q'),)),))
    states = ((0, 0), (1, 0), (2, 0))
    with pytest.raises(ValueError, match='Hermitian'):
        if solver == 'selected':
            solve_dressed_selected_vci(h, states, states)
        elif solver == 'grouped':
            solve_grouped_selected_vci(h, states, states)
        else:
            state_averaged_mcscf(h, (2, 2), target_root_indices=(0,))


@pytest.mark.parametrize('indices', [[-1], [0, 0], [0.5], [3]])
def test_feshbach_rejects_invalid_partition_indices(indices):
    from matrix_pdvci import feshbach_self_energy
    with pytest.raises(ValueError, match='indices'):
        feshbach_self_energy(np.diag([0., 1., 2.]), indices, [], 0.)


def test_feshbach_resolvent_action_and_empty_space_share_energy_convention():
    from matrix_pdvci import feshbach_self_energy
    rng = np.random.default_rng(17)
    a = rng.normal(size=(7, 7)) + 1j*rng.normal(size=(7, 7))
    h = a+a.conj().T
    p, q = [0, 1], [2, 3, 4, 5, 6]
    energy, width = .37, .2
    result = feshbach_self_energy(h, p, q, energy, broadening=width)
    r = np.linalg.inv((energy+1j*width)*np.eye(5)-h[np.ix_(q, q)])
    np.testing.assert_allclose(result.sigma, h[np.ix_(p, q)]@r@h[np.ix_(q, p)])
    np.testing.assert_allclose(result.derivative, -h[np.ix_(p, q)]@r@r@h[np.ix_(q, p)])
    empty = feshbach_self_energy(h, p, [], energy, broadening=width)
    assert empty.energy == result.energy
