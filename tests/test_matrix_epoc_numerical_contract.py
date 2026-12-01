"""Frozen numerical and compatibility contracts for the EPOC extraction."""

from __future__ import annotations

import warnings

import numpy as np
import pytest


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize(
    ("axes", "backend", "degree"),
    (
        ([6.0, 6.0, 6.0], "SPHERICAL_HARMONICS", 4),
        ([6.0, 6.0, 5.0], "SPHEROIDAL_LAME_HARMONICS", 6),
        ([6.0, 5.0, 4.0], "ELLIPSOIDAL_LAME_HARMONICS", 6),
    ),
)
def test_adaptive_epoc_certifies_energy_gradient_hessian_for_all_shape_charts(
    axes, backend, degree
) -> None:
    from matrix_epoc.cpcm import CPCMConfinement, converge_cpcm_reaction_field

    convergence = converge_cpcm_reaction_field(
        CPCMConfinement(
            center_bohr=np.zeros(3),
            semiaxes_bohr=np.asarray(axes),
            rotation=np.eye(3),
            maximum_degree=6,
        ),
        np.asarray([[0.1, 0.2, -0.1], [-0.2, 0.05, 0.15]]),
        np.asarray([0.4, -0.3]),
        minimum_degree=2,
        energy_absolute_tolerance_hartree=2.0e-6,
        gradient_absolute_tolerance_hartree_per_bohr=1.0e-5,
        hessian_absolute_tolerance_hartree_per_bohr2=5.0e-5,
    )
    assert convergence.require_convergence().converged
    assert convergence.maximum_degree == degree
    assert convergence.result.backend == backend
    assert convergence.history[-1].converged
    telemetry = convergence.scientific_validation_record().to_dict()
    assert telemetry["owner"] == "EPOC"
    assert telemetry["status"] == "PASS"


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_epoc_cpcm_energy_gradient_hessian_golden_contract() -> None:
    from matrix_epoc.cpcm import CPCMConfinement, CPCMReactionField
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from matrix_zaff.cpcm import CPCMReactionField as LegacyCPCMReactionField

    assert LegacyCPCMReactionField is CPCMReactionField
    field = CPCMReactionField.compile(
        CPCMConfinement(
            center_bohr=np.zeros(3),
            semiaxes_bohr=np.array([4.0, 6.0, 5.0]),
            rotation=np.eye(3),
            dielectric=np.inf,
            maximum_degree=5,
        )
    )
    result = field.reaction_energy_gradient_hessian(
        np.array([[0.2, 0.3, 0.1], [-0.4, 0.1, -0.2]]),
        np.array([0.7, -0.4]),
    )

    assert result.energy_hartree == pytest.approx(-0.01023350119883905, abs=2.0e-15)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        [
            -0.00270707272335988,
            -0.00072861378601223,
            -0.00091920894127229,
            0.00126582639859172,
            0.00047790460601439,
            0.00056869829110656,
        ],
        rtol=0.0,
        atol=2.0e-15,
    )
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2,
        [
            [-6.899116889414627e-3, -3.755008155815885e-5, 9.790187184183954e-6, 3.333936267112616e-3, -3.105560680122517e-5, -9.289732945708875e-6],
            [-3.755008155815885e-5, -3.160377609340515e-3, -1.079520752463662e-5, 2.034372997997249e-5, 2.130614908105577e-3, 5.421514918485088e-6],
            [9.790187184183954e-6, -1.079520752463662e-5, -4.216160078677261e-3, 7.965033761921453e-6, -1.408096236026912e-5, 2.480210830599935e-3],
            [3.333936267112616e-3, 2.034372997997249e-5, 7.965033761921457e-6, -1.594119736411184e-3, 8.365704432104566e-6, -2.558447538304771e-5],
            [-3.105560680122517e-5, 2.130614908105577e-3, -1.408096236026912e-5, 8.365704432104566e-6, -1.604493295130618e-3, 9.064916311477605e-6],
            [-9.289732945708878e-6, 5.421514918485085e-6, 2.480210830599935e-3, -2.558447538304770e-5, 9.064916311477605e-6, -1.605244600287486e-3],
        ],
        rtol=0.0,
        atol=3.0e-15,
    )


def test_epoc_confinement_energy_gradient_hessian_golden_contract() -> None:
    from matrix_epoc.confinement import EllipsoidalVdwConfinement
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from matrix_zaff.confinement import (
            EllipsoidalVdwConfinement as LegacyEllipsoidalVdwConfinement,
        )

    assert LegacyEllipsoidalVdwConfinement is EllipsoidalVdwConfinement
    field = EllipsoidalVdwConfinement(
        center_bohr=np.array([0.2, -0.1, 0.3]),
        semiaxes_bohr=np.array([8.0, 6.0, 5.0]),
        rotation=np.array(
            [
                [0.866025403784, -0.5, 0.0],
                [0.5, 0.866025403784, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        morse_parameters={"O": (0.0006, 0.5, 0.9)},
        gaussian_terms={"O": ((0.0012, 0.3, 0.8), (-0.0003, 1.4, 1.1))},
        layer_depth_bohr=2.5,
    )
    result = field.evaluate_single_type_with_hessian(
        np.array([[6.5, 1.0, 0.2]]), "O"
    )

    assert result.energy_hartree == pytest.approx(1.252724734903625e-5, abs=2.0e-17)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        [4.956327585318510e-4, -2.633125068486603e-5, -1.773448748459864e-5],
        rtol=0.0,
        atol=2.0e-16,
    )
    np.testing.assert_allclose(
        result.hessian_hartree_per_bohr2,
        [
            [9.961637138241573e-4, -7.185782148603314e-5, -3.268347938585339e-5],
            [-7.185782148603314e-5, 1.122640153379413e-4, 1.736359984581713e-6],
            [-3.268347938585339e-5, 1.736359984581713e-6, 1.785143390231295e-4],
        ],
        rtol=0.0,
        atol=2.0e-16,
    )


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("axes", ([6.0, 6.0, 6.0], [8.0, 5.0, 3.5]))
def test_epoc_reaction_field_derivatives_cover_spherical_and_anisotropic_limits(
    axes,
) -> None:
    from matrix_epoc.cpcm import CPCMConfinement, CPCMReactionField

    field = CPCMReactionField.compile(
        CPCMConfinement(
            center_bohr=np.asarray((0.1, -0.2, 0.05)),
            semiaxes_bohr=np.asarray(axes),
            rotation=np.eye(3),
            dielectric=78.4,
            maximum_degree=4,
        )
    )
    coordinates = np.asarray(((0.3, 0.2, -0.1), (-0.5, 0.1, 0.25)))
    charges = np.asarray((0.65, -0.45))
    analytic = field.reaction_energy_gradient_hessian(coordinates, charges)
    step = 2.0e-5
    numeric_gradient = np.zeros(coordinates.size)
    numeric_hessian = np.zeros((coordinates.size, coordinates.size))
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        plus_result = field.evaluate(plus.reshape(coordinates.shape), charges)
        minus_result = field.evaluate(minus.reshape(coordinates.shape), charges)
        numeric_gradient[column] = (
            plus_result.energy_hartree - minus_result.energy_hartree
        ) / (2.0 * step)
        numeric_hessian[:, column] = (
            plus_result.gradient_hartree_per_bohr
            - minus_result.gradient_hartree_per_bohr
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.gradient_hartree_per_bohr,
        numeric_gradient,
        atol=2.0e-9,
        rtol=2.0e-7,
    )
    np.testing.assert_allclose(
        analytic.hessian_hartree_per_bohr2,
        numeric_hessian,
        atol=3.0e-8,
        rtol=3.0e-6,
    )
    np.testing.assert_allclose(
        analytic.hessian_hartree_per_bohr2,
        analytic.hessian_hartree_per_bohr2.T,
        atol=2.0e-13,
        rtol=0.0,
    )


@pytest.mark.parametrize("axes", ([7.0, 7.0, 7.0], [9.0, 5.5, 3.8]))
def test_epoc_confinement_derivatives_cover_spherical_and_anisotropic_limits(
    axes,
) -> None:
    from matrix_epoc.confinement import EllipsoidalVdwConfinement

    field = EllipsoidalVdwConfinement(
        center_bohr=np.asarray((0.1, -0.2, 0.05)),
        semiaxes_bohr=np.asarray(axes),
        rotation=np.eye(3),
        morse_parameters={"X": (0.0006, 0.5, 0.9)},
        gaussian_terms={"X": ((0.0012, 0.3, 0.8),)},
        layer_depth_bohr=2.0,
    )
    coordinates = np.asarray(((5.8, 0.2, -0.1),))
    analytic = field.evaluate_single_type_with_hessian(coordinates, "X")
    step = 1.0e-5
    numeric_gradient = np.zeros(3)
    numeric_hessian = np.zeros((3, 3))
    for column in range(3):
        plus = coordinates.copy()
        minus = coordinates.copy()
        plus[0, column] += step
        minus[0, column] -= step
        plus_result = field.evaluate_single_type(plus, "X")
        minus_result = field.evaluate_single_type(minus, "X")
        numeric_gradient[column] = (
            plus_result.energy_hartree - minus_result.energy_hartree
        ) / (2.0 * step)
        numeric_hessian[:, column] = (
            plus_result.gradient_hartree_per_bohr
            - minus_result.gradient_hartree_per_bohr
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.gradient_hartree_per_bohr,
        numeric_gradient,
        atol=2.0e-10,
        rtol=2.0e-7,
    )
    np.testing.assert_allclose(
        analytic.hessian_hartree_per_bohr2,
        numeric_hessian,
        atol=2.0e-9,
        rtol=3.0e-6,
    )
