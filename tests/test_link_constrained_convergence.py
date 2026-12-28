"""Constrained stationarity excludes normal reaction forces."""

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_link.optimizer_convergence import convergence_gradient, gaussian_like_convergence


@pytest.mark.parametrize("analytic", [True, False])
def test_constraint_normal_force_does_not_prevent_tangent_convergence(analytic):
    # The free direction is x. The nonzero y,z forces are balanced by
    # constraints; stationarity and its physical units concern x only.
    settings = SimpleNamespace(
        stationary_point="minimum", freeze_inactive_sonic=True,
        convergence_profile="gaussian", energy_tolerance=1e-6,
        max_force_tolerance=1e-5, rms_force_tolerance=1e-5,
        max_displacement_tolerance=1e-4, rms_displacement_tolerance=1e-4,
    )
    full_force = np.array([2e-7, 0.02, -0.03])
    service = SimpleNamespace(
        coordinate_model=SimpleNamespace(kind="constrained_sonic"),
        project_cartesian_to_active_tangent=lambda g, xyz: np.array([g[0], 0., 0.]),
        cartesian_covector_from_optimizer=lambda g, xyz: np.array([g[0] / 2., 0., 0.]),
    )
    evaluation = SimpleNamespace(
        coordinates_angstrom=np.zeros((1, 3)),
        gradient_hartree_per_bohr=full_force if analytic else None,
    )
    # The numerical covector uses a deliberately rescaled coordinate;
    # conversion to Eh/bohr must precede applying the convergence thresholds.
    internal = np.array([2e-7 if analytic else 4e-7])
    projected = convergence_gradient(evaluation, internal, settings, service)
    np.testing.assert_allclose(projected, [2e-7, 0., 0.], atol=1e-15)
    assert all(gaussian_like_convergence(settings, 0., projected, np.zeros(3)).values())
    assert not gaussian_like_convergence(settings, 0., full_force, np.zeros(3))["max_force"]
