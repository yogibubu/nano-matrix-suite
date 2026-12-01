import numpy as np
import pytest


def test_curvilinear_sonic_hessian_contains_gradient_curvature_term():
    from matrix_gf import curvilinear_sonic_force_constants

    # q=x^2 at x=2: d2V/dq2 = H/(4x^2) - g/(4x^3).
    coordinate = np.asarray([2.0])

    def b_matrix(coords):
        return np.asarray([[2.0 * float(coords[0])]])

    result = curvilinear_sonic_force_constants(
        np.asarray([[3.0]]),
        np.asarray([5.0]),
        coordinate,
        b_matrix,
        internal_step=1.0e-5,
    )
    assert result[0, 0] == pytest.approx(3.0 / 16.0 - 5.0 / 32.0, abs=2.0e-9)


def test_curvilinear_and_ordinary_hessians_coincide_at_stationary_point():
    from matrix_gf import curvilinear_sonic_force_constants

    coordinate = np.asarray([2.0])
    result = curvilinear_sonic_force_constants(
        np.asarray([[3.0]]),
        np.asarray([0.0]),
        coordinate,
        lambda coords: np.asarray([[2.0 * float(coords[0])]]),
    )
    assert result[0, 0] == pytest.approx(3.0 / 16.0)


def test_sonic_qim_direction_is_wilson_metric_normalized():
    from matrix_gf import sonic_qim_direction

    force_constants = np.diag([-0.04, 0.25, 0.49])
    g_matrix = np.diag([4.0, 1.0, 0.25])

    result = sonic_qim_direction(force_constants, g_matrix)

    assert result.negative_mode_count == 1
    assert result.eigenvalue == pytest.approx(-0.16)
    assert result.frequency_cm < 0.0
    np.testing.assert_allclose(result.sonic_direction, [2.0, 0.0, 0.0])
    np.testing.assert_allclose(result.constraint_covector, [0.5, 0.0, 0.0])
    assert result.sonic_direction @ np.linalg.inv(g_matrix) @ result.sonic_direction == pytest.approx(1.0)


def test_sonic_transverse_modes_remove_path_and_measure_relaxation():
    from matrix_gf import sonic_transverse_modes

    force_constants = np.diag([-0.04, 0.25, 0.49])
    g_matrix = np.diag([4.0, 1.0, 0.25])
    path_tangent = np.asarray([2.0, 0.0, 0.0])

    relaxed = sonic_transverse_modes(
        force_constants,
        g_matrix,
        path_tangent,
        gradient=np.asarray([0.2, 0.0, 0.0]),
    )
    unrelaxed = sonic_transverse_modes(
        force_constants,
        g_matrix,
        path_tangent,
        gradient=np.asarray([0.2, 0.1, 0.0]),
    )

    metric = np.linalg.inv(g_matrix)
    np.testing.assert_allclose(
        relaxed.transverse_basis.T @ metric @ relaxed.transverse_basis,
        np.eye(2),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        relaxed.path_tangent @ metric @ relaxed.transverse_basis,
        np.zeros(2),
        atol=1.0e-12,
    )
    assert relaxed.gradient_transverse_fraction == pytest.approx(0.0)
    assert unrelaxed.gradient_transverse_fraction > 0.0
    assert relaxed.maximum_path_hessian_coupling == pytest.approx(0.0)


def test_sonic_qim_direction_rejects_higher_order_saddle_by_default():
    from matrix_gf import sonic_qim_direction

    with pytest.raises(ValueError, match="first-order saddle"):
        sonic_qim_direction(np.diag([-0.2, -0.1, 0.3]), np.eye(3))
