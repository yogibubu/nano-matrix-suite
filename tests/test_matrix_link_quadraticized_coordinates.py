import math
from types import SimpleNamespace

import numpy as np
import pytest


def test_quadraticized_coordinate_maps_are_invertible_on_the_local_branch():
    from matrix_link.quadraticized_coordinates import (
        GAUSSIAN,
        MORSE,
        PERIODIC,
        QuadraticizedCoordinateMap,
    )

    coordinate_map = QuadraticizedCoordinateMap(
        (MORSE, GAUSSIAN, PERIODIC),
        np.asarray((0.6, 0.8, 1.0)),
        np.asarray((math.nan, math.nan, 2.0 * math.pi / 3.0)),
    )
    physical = np.asarray((0.25, -0.35, 0.42))
    transformed = coordinate_map.forward(physical)
    recovered, scale = coordinate_map.inverse(transformed)

    assert scale == pytest.approx(1.0)
    assert recovered == pytest.approx(physical, abs=1.0e-13)


def test_linear_component_is_an_exact_identity():
    from matrix_link.quadraticized_coordinates import LINEAR, QuadraticizedCoordinateMap

    coordinate_map = QuadraticizedCoordinateMap(
        (LINEAR,),
        np.asarray((1.0,)),
        np.asarray((math.nan,)),
        alphas=np.asarray((1.0,)),
    )
    physical = np.asarray((2.75,))
    assert np.array_equal(coordinate_map.forward(physical), physical)
    recovered, scale = coordinate_map.inverse(physical)
    assert np.array_equal(recovered, physical)
    assert scale == 1.0


def test_quadratic_energy_reproduces_morse_gaussian_and_fourier_diagonals():
    from matrix_link.quadraticized_coordinates import (
        GAUSSIAN,
        MORSE,
        PERIODIC,
        QuadraticizedCoordinateMap,
    )

    widths = np.asarray((0.5, 0.7, 1.0))
    period = 2.0 * math.pi / 3.0
    coordinate_map = QuadraticizedCoordinateMap(
        (MORSE, GAUSSIAN, PERIODIC),
        widths,
        np.asarray((math.nan, math.nan, period)),
    )
    step = np.asarray((0.2, -0.3, 0.4))
    curvature = np.asarray((0.8, 0.4, 0.2))
    quadratic = 0.5 * curvature * coordinate_map.forward(step) ** 2

    expected_morse = (
        0.5
        * curvature[0]
        * widths[0] ** 2
        * (1.0 - math.exp(-step[0] / widths[0])) ** 2
    )
    expected_gaussian = (
        curvature[1]
        * widths[1] ** 2
        * (1.0 - math.exp(-0.5 * (step[1] / widths[1]) ** 2))
    )
    frequency = 2.0 * math.pi / period
    expected_periodic = curvature[2] / frequency**2 * (
        1.0 - math.cos(frequency * step[2])
    )

    assert quadratic == pytest.approx(
        (expected_morse, expected_gaussian, expected_periodic), abs=1.0e-14
    )


def test_morse_hessian_transform_includes_the_curvilinear_connection():
    from matrix_link.quadraticized_coordinates import MORSE, QuadraticizedCoordinateMap

    coordinate_map = QuadraticizedCoordinateMap(
        (MORSE,), np.asarray((0.5,)), np.asarray((math.nan,))
    )
    transformed = coordinate_map.hessian_at_origin(
        np.asarray((0.12,)),
        np.asarray(((0.7,),)),
    )

    assert transformed[0, 0] == pytest.approx(0.7 + 0.12 / 0.5)


def test_quadraticized_metric_distance_is_the_constant_metric_norm_of_u():
    from matrix_link.optimizer import _quadraticized_metric_step_angstrom
    from matrix_link.quadraticized_coordinates import MORSE, QuadraticizedCoordinateMap

    coordinate_map = QuadraticizedCoordinateMap(
        (MORSE,), np.asarray((0.5,)), np.asarray((math.nan,))
    )
    physical = np.asarray((0.2,))
    transformed = coordinate_map.forward(physical)
    distance = _quadraticized_metric_step_angstrom(
        coordinate_map,
        physical,
        np.asarray(((4.0,),)),
        atom_count=2,
    )

    from matrix_link.optimizer import ANGSTROM_TO_BOHR

    assert distance == pytest.approx(
        2.0 * abs(transformed[0]) / (ANGSTROM_TO_BOHR * math.sqrt(2.0))
    )


def test_quadraticized_inverse_preserves_direction_at_a_finite_image_boundary():
    from matrix_link.quadraticized_coordinates import (
        GAUSSIAN,
        PERIODIC,
        QuadraticizedCoordinateMap,
    )

    coordinate_map = QuadraticizedCoordinateMap(
        (GAUSSIAN, PERIODIC),
        np.ones(2),
        np.asarray((math.nan, 2.0 * math.pi)),
    )
    requested = np.asarray((4.0, 2.0))
    physical, scale = coordinate_map.inverse(requested)

    assert 0.0 < scale < 1.0
    assert coordinate_map.forward(physical) == pytest.approx(scale * requested)


def test_quadraticized_rfo_classifies_direct_sonic_coordinates_by_symmetry_and_period():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _build_quadraticized_coordinate_map
    from matrix_link.quadraticized_coordinates import GAUSSIAN, MORSE, PERIODIC

    definition = SimpleNamespace(
        point_group="C2V",
        gics=(
            SimpleNamespace(irrep="A1"),
            SimpleNamespace(irrep="B1"),
            SimpleNamespace(irrep="A1"),
        ),
    )
    model = SimpleNamespace(
        kind="sonic",
        labels=("symmetric", "antisymmetric", "torsion"),
        sonic_from_coordinates=None,
    )
    service = SimpleNamespace(
        coordinate_model=model,
        _sonic_definition=definition,
        _sonic_coordinate_indices=(0, 1, 2),
        _sonic_periodic_periods={2: 2.0 * math.pi / 3.0},
        _sonic_periodic_gic_components={2: (("D1", 1.0),)},
        gdv_internal_coordinate_scales=lambda: np.asarray((2.0, 1.0, 1.0)),
    )

    coordinate_map = _build_quadraticized_coordinate_map(
        service,
        OptimizerSettings(step_model="quadraticized_rfo"),
    )

    assert coordinate_map.kinds == (MORSE, GAUSSIAN, PERIODIC)
    assert coordinate_map.scales == pytest.approx((0.5, 1.0, 1.0))
    assert coordinate_map.periods[2] == pytest.approx(2.0 * math.pi / 3.0)


def test_quadraticized_rfo_leaves_collective_sonic_rows_linear():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _build_quadraticized_coordinate_map
    from matrix_link.quadraticized_coordinates import LINEAR

    collective = tuple((f"P{index}", 1.0 / math.sqrt(5.0)) for index in range(5))
    definition = SimpleNamespace(
        point_group="C1",
        gics=(SimpleNamespace(irrep="A", coefficients=collective, family="STRETCH"),),
        primitives=(),
    )
    model = SimpleNamespace(kind="sonic", labels=("collective",), sonic_from_coordinates=None)
    service = SimpleNamespace(
        coordinate_model=model,
        _sonic_definition=definition,
        _sonic_coordinate_indices=(0,),
        _sonic_periodic_periods={},
        _sonic_periodic_gic_components={},
        gdv_internal_coordinate_scales=lambda: np.asarray((1.0,)),
    )

    coordinate_map = _build_quadraticized_coordinate_map(
        service, OptimizerSettings(step_model="quadraticized_rfo")
    )

    assert coordinate_map.kinds == (LINEAR,)


def test_step_model_dispatch_accepts_quadraticized_rfo_with_a_larger_trust_radius():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer_limited_memory import select_minimum_step_model

    settings = OptimizerSettings(
        step_model="quadraticized-rfo",
        trust_radius=0.4,
        max_trust_radius=0.8,
    )
    selection = select_minimum_step_model(
        settings.step_model,
        active_coordinates=12,
        minimum_task=True,
        analytic_gradient_requested=True,
        joint_coordinate_schedule=True,
        dynamic_chart_lifecycle=False,
        minimum_active_coordinates=512,
        dense_memory_limit_bytes=256 * 1024 * 1024,
    )

    assert settings.trust_radius == pytest.approx(0.4)
    assert settings.max_trust_radius == pytest.approx(0.8)
    assert selection.selected == "quadraticized_rfo"
    assert selection.reason == "explicit_quadraticized_rfo"


def test_projected_quadraticization_preserves_task_rank_and_local_hessian():
    from matrix_link.quadraticized_coordinates import (
        GAUSSIAN,
        MORSE,
        QuadraticizedCoordinateMap,
        ProjectedQuadraticizedCoordinateMap,
    )

    components = QuadraticizedCoordinateMap(
        (MORSE, GAUSSIAN, MORSE),
        np.asarray([0.8, 1.2, 1.0]),
        np.full(3, np.nan),
    )
    projection = np.asarray([[1.0, 0.2], [0.3, 1.0], [-0.4, 0.5]])
    coordinate_map = ProjectedQuadraticizedCoordinateMap(components, projection)
    physical = np.asarray([0.13, -0.08])
    image = coordinate_map.forward(physical)
    recovered, factor = coordinate_map.inverse(image)
    assert factor == pytest.approx(1.0)
    np.testing.assert_allclose(recovered, physical, atol=1.0e-10)

    gradient = np.asarray([0.11, -0.07])
    hessian = np.asarray([[0.8, 0.15], [0.15, -0.3]])
    transformed = coordinate_map.hessian_at_origin(gradient, hessian)
    step = np.asarray([1.0e-4, -2.0e-4])
    physical_model = gradient @ step + 0.5 * step @ hessian @ step
    image_step = coordinate_map.forward(step)
    transformed_model = gradient @ image_step + 0.5 * image_step @ transformed @ image_step
    assert transformed_model == pytest.approx(physical_model, abs=1.0e-10)


def test_link_cli_exposes_quadraticized_rfo():
    from matrix_cli.parser import build_parser

    args = build_parser().parse_args(
        [
            "link",
            "optimize",
            "molecule.xyzin",
            "--run-dir",
            "run",
            "--step-model",
            "quadraticized-rfo",
            "--trust-radius",
            "0.4",
            "--max-trust-radius",
            "0.8",
        ]
    )

    assert args.step_model == "quadraticized-rfo"
    assert args.trust_radius == pytest.approx(0.4)
    assert args.max_trust_radius == pytest.approx(0.8)
