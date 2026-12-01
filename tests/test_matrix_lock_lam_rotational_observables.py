import numpy as np
import pytest
from matrix_rovib import LAMRotationSurface
from matrix_rovib.lam_rotational_observables import lam_rotational_observables


def problem():
    q = np.arange(13) * 2 * np.pi / 13
    n = len(q)
    rho = np.zeros((n, 3, 1))
    rho[:, 0, 0] = 0.17
    surface = LAMRotationSurface(
        coordinates=(q,),
        potential_MHz=180 * (1 - np.cos(q)) + 12 * np.sin(2 * q),
        F_MHz=np.full((n, 1, 1), 90.0),
        rho=rho,
        R_MHz=np.broadcast_to(np.diag([1000.0, 700.0, 500.0]), (n, 3, 3)),
        periodic=(True,),
    )
    return surface, dict(
        lam_states=9,
        variables=[
            dict(path="potential.scale", initial=1.0, scale=0.2),
            dict(path="rho.scale", initial=1.0, scale=0.2),
            dict(path="R.offset.0.0", initial=0.0, scale=10.0),
        ],
        options=dict(basis_response_states=4),
    )


def test_physical_rotational_observable_derivatives_match_resolves():
    surface, request = problem()
    values = np.array([1.0, 1.0, 0.0])
    result = lam_rotational_observables(surface, request, values)
    for k in range(3):
        step = np.eye(3)[k] * 1.0e-4
        plus = np.array(
            lam_rotational_observables(surface, request, values + step)["constants_MHz"]
        )
        minus = np.array(
            lam_rotational_observables(surface, request, values - step)["constants_MHz"]
        )
        np.testing.assert_allclose(
            np.array(result["jacobian"])[:, k], (plus - minus) / 2.0e-4, rtol=2.0e-4, atol=1.0e-6
        )
    assert result["constants_MHz"][0] != pytest.approx(1000.0, abs=1.0e-5)


def test_rigid_limit_and_rotational_order_definition():
    from dataclasses import replace

    surface, request = problem()
    surface = replace(surface, rho=surface.rho * 0)
    result = lam_rotational_observables(surface, request)
    np.testing.assert_allclose(result["constants_MHz"], [1000.0, 700.0, 500.0], atol=1.0e-9)
    distorted = replace(surface, quartic_distortion_MHz=np.ones((13, 5)) * 0.1)
    np.testing.assert_allclose(
        lam_rotational_observables(distorted, request)["constants_MHz"],
        result["constants_MHz"],
        atol=1.0e-9,
    )
