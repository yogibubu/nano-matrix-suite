import numpy as np
import pytest


def test_qim_displaced_sonic_values_uses_mass_scaled_direction():
    from matrix_link import qim_displaced_sonic_values

    target = qim_displaced_sonic_values(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([0.5, -0.25, 0.0]),
        0.4,
    )
    np.testing.assert_allclose(target, [1.2, 1.9, 3.0])


def test_qim_transverse_model_projects_full_sonic_contract():
    from matrix_link import OptimizerCoordinateModel, qim_transverse_coordinate_model

    sonic = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q1", "q2", "q3"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )
    basis = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    transverse = qim_transverse_coordinate_model(sonic, basis)

    assert transverse.labels == ("QIM_T001", "QIM_T002")
    assert transverse.sonic_labels == sonic.labels
    np.testing.assert_allclose(transverse.sonic_from_coordinates, basis)
    np.testing.assert_allclose(transverse.projected_unit_scales, np.ones(2))
    assert transverse.exact_projected_targets is True
    np.testing.assert_allclose(transverse.directions_angstrom, basis.T)


def test_qim_transverse_model_requires_one_removed_direction():
    from matrix_link import OptimizerCoordinateModel, qim_transverse_coordinate_model

    sonic = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q1", "q2", "q3"),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )
    with pytest.raises(ValueError, match="nSONIC-1"):
        qim_transverse_coordinate_model(sonic, np.eye(3))
