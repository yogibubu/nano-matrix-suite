from __future__ import annotations

import numpy as np
import pytest

from matrix_link.saddle_rfo import (
    condition_aware_reaction_mode,
    dual_shift_partitioned_rfo_step,
    gdv_dxrfo_step,
    gdv_gdirfo_step,
    generalized_rfo_subspace_step,
    index_one_spectrum,
    restricted_partitioned_rfo_step,
    symmetric_multisecant_hessian_refresh,
)


@pytest.mark.parametrize(
    ("eigenvalues", "gradient", "raw_index"),
    [
        (np.asarray([0.10, 0.50, 1.20]), np.asarray([0.20, -0.10, 0.30]), 0),
        (np.asarray([-0.40, 0.50, 1.20]), np.asarray([0.20, -0.10, 0.30]), 1),
        (np.asarray([-0.80, -0.20, 0.60]), np.asarray([0.20, -0.10, 0.30]), 2),
    ],
)
def test_gdv_gdirfo_matches_fortran_equations_for_every_raw_index(
    eigenvalues,
    gradient,
    raw_index,
):
    result = gdv_gdirfo_step(eigenvalues, gradient)

    assert result.ok
    expected_lambda0 = 0.5 * (
        eigenvalues[0]
        + np.sqrt(eigenvalues[0] ** 2 + 4.0 * gradient[0] ** 2)
    )
    assert result.lambda0 == pytest.approx(expected_lambda0, abs=1.0e-15)
    assert result.lambda_stable is not None
    assert result.raw_index == raw_index
    np.testing.assert_array_equal(result.eigenvalues, eigenvalues)

    # l103.F works with force F=-gradient and forms
    # Temp=-F/(Lambda-Eigen), which is gradient/(Lambda-Eigen).
    np.testing.assert_allclose(
        result.step[0],
        gradient[0] / (result.lambda0 - eigenvalues[0]),
        rtol=1.0e-7,
        atol=1.0e-9,
    )
    np.testing.assert_allclose(
        result.step[1:],
        gradient[1:] / (result.lambda_stable - eigenvalues[1:]),
        rtol=1.0e-7,
        atol=1.0e-9,
    )
    assert result.lambda_stable == pytest.approx(
        np.sum(gradient[1:] ** 2 / (result.lambda_stable - eigenvalues[1:])),
        rel=1.0e-7,
        abs=1.0e-9,
    )
    assert result.lambda_stable < eigenvalues[1] - 1.0e-4


def test_gdv_gdirfo_uses_the_first_ordered_mode_without_index_conditioning():
    eigenvalues = np.asarray([-0.80, -0.20, 0.60])
    result = gdv_gdirfo_step(eigenvalues, np.asarray([0.20, -0.10, 0.30]))

    assert result.raw_index == 2
    assert result.ok
    assert result.lambda_stable is not None
    assert result.lambda_stable < eigenvalues[1]
    assert result.lambda0 > eigenvalues[0]
    assert np.count_nonzero(result.eigenvalues < 0.0) == 2


def test_gdv_gdirfo_one_mode_uses_only_the_transition_root():
    result = gdv_gdirfo_step(np.asarray([0.20]), np.asarray([0.30]))

    assert result.lambda_stable is None
    assert result.ok
    assert result.raw_index == 0
    assert result.step[0] == pytest.approx(
        0.30 / (result.lambda0 - 0.20),
        rel=1.0e-14,
    )


def test_gdv_gdirfo_rejects_an_unordered_spectrum():
    with pytest.raises(ValueError, match="ordered Hessian spectrum"):
        gdv_gdirfo_step(
            np.asarray([0.50, -0.20, 1.20]),
            np.asarray([0.20, -0.10, 0.30]),
        )


def test_gdv_gdirfo_reports_fortran_root_separation_failure_without_exception():
    result = gdv_gdirfo_step(
        np.asarray([-0.80, -0.20, 0.60]),
        np.asarray([0.20, 0.0, 0.0]),
    )

    assert not result.ok
    np.testing.assert_array_equal(result.step, np.zeros(3))
    assert result.lambda_stable is not None
    assert result.lambda_stable > -0.2001


@pytest.mark.parametrize(
    ("eigenvalues", "raw_index", "fortran_step"),
    [
        (
            np.asarray([0.10, 0.50, 1.20]),
            0,
            np.asarray([0.1, 0.17036690064147700, -0.23310594286969591]),
        ),
        (
            np.asarray([-0.40, 0.50, 1.20]),
            1,
            np.asarray([0.41421356237309503, 0.17036690064147700, -0.23310594286969591]),
        ),
        (
            np.asarray([-0.80, -0.20, 0.60]),
            2,
            np.asarray([0.23606797749978969, 0.75, -0.34762262571954938]),
        ),
    ],
)
def test_gdv_dxrfo_matches_first_order_saddle_source_branches(
    eigenvalues,
    raw_index,
    fortran_step,
):
    gradient = np.asarray([0.20, -0.10, 0.30])
    result = gdv_dxrfo_step(eigenvalues, gradient)

    assert result.ok
    assert result.raw_index == raw_index
    np.testing.assert_array_equal(result.eigenvalues, eigenvalues)
    # Values produced by compiling utilam.F:DXRFO directly with Neg=1,
    # NGoDwn=0, DXMaxT=0.3, IEStpM=0 and the identity eigenvector matrix.
    np.testing.assert_allclose(result.step, fortran_step, rtol=0.0, atol=2.0e-15)
    if raw_index == 0:
        # DXRFO caps a positive first mode by the stable-partition step norm
        # and by StpMxD=0.1 in the standard non-QST path.
        assert result.step[0] == pytest.approx(0.1, abs=1.0e-15)
    else:
        assert result.step[0] == pytest.approx(
            gradient[0] / (result.lambda0 - eigenvalues[0]),
            rel=1.0e-14,
        )
    if raw_index == 2:
        # utilam.F uses max(2.5*DXMaxT, the raw component), capped at 1.0.
        assert result.step[1] == pytest.approx(0.75, abs=1.0e-15)
    else:
        assert result.lambda_stable is not None
        np.testing.assert_allclose(
            result.step[1:],
            gradient[1:] / (result.lambda_stable - eigenvalues[1:]),
            rtol=1.0e-14,
            atol=1.0e-14,
        )


def test_gdv_dxrfo_reproduces_accepted_readallgic_ts1_first_step_shifts():
    # Rounded matrix and force table printed by the accepted GDV/SONIC TS1
    # log.  The source log reports Lambda0=6.076981043D-05 and
    # Lambda=-1.12130748D-01; the tolerances account for its five-decimal
    # Hessian/force printout.
    hessian = np.asarray(
        [
            [-0.02178, 0.00101, 0.03226],
            [0.00101, 1.41017, -0.00618],
            [0.03226, -0.00618, -0.12838],
        ]
    )
    force = np.asarray([-0.09632, 0.12147, -0.03038])
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    result = gdv_dxrfo_step(eigenvalues, -(eigenvectors.T @ force))

    assert result.ok
    assert result.raw_index == 2
    assert result.lambda0 == pytest.approx(6.076981043e-5, rel=3.2e-3)
    assert result.lambda_stable == pytest.approx(-1.12130748e-1, rel=3.0e-5)
    assert np.max(np.abs(result.step)) == pytest.approx(1.0, abs=1.0e-15)


@pytest.mark.parametrize(
    ("raw", "mode", "raw_index"),
    [
        (np.asarray([0.2, 1.0, 3.0]), 1, 0),
        (np.asarray([-0.2, 1.0, 3.0]), 0, 1),
        (np.asarray([-3.0, -0.2, 1.0]), 1, 2),
    ],
)
def test_index_one_spectrum_is_general_for_every_raw_hessian_index(
    raw,
    mode,
    raw_index,
):
    effective, floor, condition, observed_index = index_one_spectrum(
        raw,
        mode,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e3,
    )

    assert observed_index == raw_index
    assert np.count_nonzero(effective < 0.0) == 1
    assert effective[mode] < 0.0
    assert np.all(np.delete(effective, mode) > 0.0)
    assert np.min(np.abs(effective)) >= floor
    assert condition <= 1.0e3 * (1.0 + 1.0e-14)


@pytest.mark.parametrize(
    "raw",
    [
        np.asarray([0.2, 1.0, 3.0]),
        np.asarray([-0.2, 1.0, 3.0]),
        np.asarray([-3.0, -0.2, 1.0]),
    ],
)
def test_zero_gradient_has_a_finite_zero_prfo_step_for_every_raw_index(raw):
    result = restricted_partitioned_rfo_step(
        raw,
        np.zeros(3),
        0,
        maximum_step_norm=0.2,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e8,
    )

    np.testing.assert_array_equal(result.step, np.zeros(3))
    assert result.restricted is False
    assert result.alpha == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("raw", "mode"),
    [
        (np.asarray([0.2, 1.0, 3.0]), 2),
        (np.asarray([-0.2, 1.0, 3.0]), 1),
        (np.asarray([-3.0, -0.2, 1.0]), 0),
    ],
)
def test_prfo_is_continuous_as_the_gradient_vanishes_for_every_raw_index(raw, mode):
    norms = []
    for magnitude in (1.0e-6, 1.0e-9, 1.0e-12, 0.0):
        result = restricted_partitioned_rfo_step(
            raw,
            magnitude * np.asarray([1.0, -0.5, 0.25]),
            mode,
            maximum_step_norm=0.2,
            absolute_floor=1.0e-4,
            maximum_condition=1.0e8,
        )
        assert np.all(np.isfinite(result.step))
        norms.append(float(np.linalg.norm(result.step)))

    assert norms[-1] == 0.0
    assert all(
        left >= right
        for left, right in zip(norms[:-1], norms[1:], strict=True)
    )
    assert norms[-2] < 1.0e-8


@pytest.mark.parametrize("maximize", [False, True])
def test_generalized_rfo_step_satisfies_its_stationary_equation(maximize):
    curvatures = np.asarray([-0.7]) if maximize else np.asarray([0.4, 3.0])
    gradient = np.asarray([0.3]) if maximize else np.asarray([0.9, -0.35])
    alpha = 7.5
    step = generalized_rfo_subspace_step(
        curvatures,
        gradient,
        maximize=maximize,
        alpha=alpha,
    )
    root = float(gradient @ step)

    np.testing.assert_allclose(
        (curvatures - alpha * root) * step,
        -gradient,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_restricted_prfo_uses_one_common_alpha_and_reaches_trust_boundary():
    target = 0.025
    result = restricted_partitioned_rfo_step(
        np.asarray([-0.35, 0.8, 2.4]),
        np.asarray([0.8, 0.3, -0.45]),
        0,
        maximum_step_norm=target,
        absolute_floor=1.0e-12,
        maximum_condition=1.0e12,
    )

    assert result.restricted is True
    assert result.alpha > 1.0
    assert np.linalg.norm(result.step) <= target * (1.0 + 1.0e-12)
    assert np.linalg.norm(result.step) >= target * (1.0 - 1.0e-8)


def test_spectral_floor_preserves_stiffness_magnitudes_without_raw_sign_leakage():
    raw = np.asarray([-100.0, -1.0e-12, 0.5])
    effective, floor, condition, _raw_index = index_one_spectrum(
        raw,
        1,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e4,
    )

    assert floor == pytest.approx(0.01)
    np.testing.assert_allclose(effective, np.asarray([100.0, -0.01, 0.5]))
    assert condition == pytest.approx(1.0e4)


def test_multi_negative_mode_changes_only_across_isotropic_reaction_baseline():
    candidates = np.eye(4)
    reaction = np.asarray([[0.05], [0.90], [0.10], [0.0]])
    selected = condition_aware_reaction_mode(
        np.asarray([-2.0, -0.4, 0.3, 1.0]),
        candidates,
        reaction,
        0,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e8,
    )

    assert selected.index == 1
    assert selected.policy == "conditioned_reaction_subspace"
    assert selected.default_overlap < selected.isotropic_overlap
    assert selected.selected_overlap > selected.isotropic_overlap


def test_multi_negative_mode_keeps_resolved_default_without_empirical_threshold():
    candidates = np.eye(4)
    reaction = np.asarray([[0.60], [0.80], [0.0], [0.0]])
    selected = condition_aware_reaction_mode(
        np.asarray([-2.0, -0.4, 0.3, 1.0]),
        candidates,
        reaction,
        0,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e8,
    )

    assert selected.index == 0
    assert selected.policy == "ordinal_reaction_subspace_not_decisive"


def test_index_zero_uses_reaction_subspace_instead_of_ordinal_mode_zero():
    selected = condition_aware_reaction_mode(
        np.asarray([0.2, 1.0, 3.0]),
        np.eye(3),
        np.asarray([[0.0], [1.0], [0.0]]),
        0,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e8,
    )
    assert selected.index == 1
    assert selected.policy == "reaction_subspace_index_zero"


def test_dual_shift_partitioned_rfo_reconditions_higher_raw_index():
    result = dual_shift_partitioned_rfo_step(
        np.asarray([-2.0, -0.4, 1.0]),
        np.asarray([0.8, 0.3, -0.45]),
        1,
        absolute_floor=1.0e-4,
        maximum_condition=1.0e8,
    )
    assert result.raw_index == 2
    assert result.ascending_shift > 0.0
    assert result.descending_shift is not None
    assert result.descending_shift < 0.0
    assert result.ascending_shift != pytest.approx(result.descending_shift)
    assert np.count_nonzero(result.effective_eigenvalues < 0.0) == 1


@pytest.mark.parametrize("raw_index", [0, 2])
def test_symmetric_multisecant_refresh_resolves_sampled_index_subspace(raw_index):
    hessian = np.diag([1.0, 2.0, 3.0])
    if raw_index == 2:
        hessian[:2, :2] *= -1.0
    directions = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    sampled = np.asarray([[-0.5, 0.2], [0.2, 0.8], [0.1, -0.3]])

    refreshed = symmetric_multisecant_hessian_refresh(
        hessian,
        directions,
        sampled,
    )

    np.testing.assert_allclose(refreshed, refreshed.T, atol=1.0e-14)
    np.testing.assert_allclose(refreshed @ directions, sampled, atol=1.0e-14)
    assert np.count_nonzero(np.linalg.eigvalsh(refreshed) < 0.0) == 1
