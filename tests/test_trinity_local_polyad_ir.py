"""IR strengths after local quadratic and anharmonic polyad mixing."""

import numpy as np
import pytest

from matrix_trinity import (
    build_local_quadratic_model,
    solve_local_algebraic_ir,
    solve_local_polyad_ir,
)
from matrix_trinity.algebraic_local_ir import _apply_polynomial
from matrix_trinity.algebraic_local_x import _polynomials
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


def _inputs(frequencies, coupling):
    n = len(frequencies)
    kq = np.zeros((n, n))
    kp = np.zeros((n, n))
    kq[0, 1] = kq[1, 0] = coupling
    kp[0, 1] = kp[1, 0] = coupling
    mu1 = np.zeros((3, n))
    mu1[0] = (1.0, 0.0)
    return (np.array(frequencies, dtype=float), kq, kp,
            np.zeros((n,) * 3), np.zeros((n,) * 4),
            np.zeros((n,) * 3), np.zeros((n,) * 4),
            mu1, np.zeros((3, n, n)), np.zeros((3, n, n, n)))


def test_near_degenerate_local_k_polyad_borrows_ir_intensity_exactly():
    inputs = _inputs((3000.0, 3008.0), 20.0)
    states = ((0, 0), (1, 0), (0, 1))
    model = build_local_quadratic_model((0.0, 3000.0, 3008.0), {}, {(1, 2): 20.0})
    assert model.polyads == ((1, 2),)
    result = solve_local_polyad_ir(model, states, *inputs, ground_state_index=0)
    block = np.array(((3000.0, 20.0), (20.0, 3008.0)))
    energies, vectors = np.linalg.eigh(block)
    expected_moments = vectors[0] / np.sqrt(2)
    np.testing.assert_allclose(result.transition_energies_cm, energies, atol=1e-10)
    np.testing.assert_allclose(result.dipole_moments_au[:, 0], expected_moments, atol=1e-10)
    np.testing.assert_allclose(result.ir_intensities_km_mol,
                               IR_TRANSITION_FACTOR * energies * expected_moments**2,
                               rtol=1e-12)
    assert all(result.ir_intensities_km_mol > 0)
    np.testing.assert_allclose(result.moment_orders_au[1:], 0, atol=1e-12)


def test_fermi_polyad_rotates_dressed_overtone_moment():
    frequencies = np.array((100.0, 200.0))
    states = ((0, 0), (0, 1), (2, 0))
    f3 = np.zeros((2, 2, 2))
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 12.0
    zero2 = np.zeros((2, 2))
    _, c, _ = _polynomials(zero2, zero2, f3, np.zeros((2,) * 4),
                           np.zeros((2,) * 3), np.zeros((2,) * 4))
    edge = _apply_polynomial(states[1], c)[states[2]].real
    model = build_local_quadratic_model((0.0, 200.0, 200.0), {(1, 2): edge}, {})
    mu1 = np.zeros((3, 2))
    mu1[0, 1] = 1.0
    result = solve_local_polyad_ir(
        model, states, frequencies, zero2, zero2, f3,
        np.zeros((2,) * 4), np.zeros((2,) * 3), np.zeros((2,) * 4),
        mu1, np.zeros((3, 2, 2)), np.zeros((3, 2, 2, 2)),
        ground_state_index=0,
    )
    assert model.polyads == ((1, 2),)
    assert min(result.ir_intensities_km_mol) > 0
    assert max(result.ir_intensities_km_mol) / min(result.ir_intensities_km_mol) < 2


def test_k_and_fermi_edges_share_one_polyad_and_rotate_the_bare_ir_operator():
    states = ((0, 0), (1, 0), (0, 1), (2, 0))
    frequencies = np.array((100.0, 200.0))
    kq = np.array(((0.0, 10.0), (10.0, 0.0)))
    kp = kq.copy()
    f3 = np.zeros((2, 2, 2))
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 6.0
    _, c, _ = _polynomials(kq, kp, f3, np.zeros((2,) * 4),
                           np.zeros((2,) * 3), np.zeros((2,) * 4))
    fermi = _apply_polynomial(states[2], c)[states[3]].real
    model = build_local_quadratic_model(
        (0.0, 100.0, 200.0, 200.0), {(2, 3): fermi}, {(1, 2): 10.0},
        frequency_tolerance_cm=0.2,
    )
    assert model.polyads == ((1, 2, 3),)
    mu1 = np.zeros((3, 2))
    mu1[0] = (1.0, 0.2)
    result = solve_local_polyad_ir(
        model, states, frequencies, kq, kp, f3,
        np.zeros((2,) * 4), np.zeros((2,) * 3), np.zeros((2,) * 4),
        mu1, np.zeros((3, 2, 2)), np.zeros((3, 2, 2, 2)),
        ground_state_index=0,
    )
    bare = np.array((1.0, 0.2, 0.0)) / np.sqrt(2)
    expected = bare @ model.operative_spectrum().eigenvectors[0]
    np.testing.assert_allclose(result.moment_orders_au[0, :, 0], expected, atol=1e-12)
    assert len(result.ir_intensities_km_mol) == 3


def test_mismatched_k_edges_are_rejected_before_intensity_rotation():
    inputs = _inputs((3000.0, 3008.0), 20.0)
    model = build_local_quadratic_model((0.0, 3000.0, 3008.0), {}, {(1, 2): 19.0})
    with pytest.raises(ValueError, match="K edges differ"):
        solve_local_polyad_ir(model, ((0, 0), (1, 0), (0, 1)), *inputs,
                              ground_state_index=0)


def test_external_k_operator_matches_nonresonant_local_ir_contractions():
    inputs = list(_inputs((3.0, 1.7), 0.04))
    inputs[2][0, 1] = inputs[2][1, 0] = 0.01
    states = ((0, 0), (1, 0), (0, 1))
    model = build_local_quadratic_model((0.0, 3.0, 1.7), {}, {(1, 2): 0.025},
                                        frequency_tolerance_cm=1.0)
    assert not model.polyads
    polyad = solve_local_polyad_ir(model, states, *inputs, ground_state_index=0)
    ordinary = solve_local_algebraic_ir(*inputs, states[1:])
    np.testing.assert_allclose(polyad.moment_orders_au,
                               ordinary.moment_orders_au, atol=1e-12)
