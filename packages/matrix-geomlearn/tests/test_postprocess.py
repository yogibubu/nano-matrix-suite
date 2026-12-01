import numpy as np

from matrix_geomlearn.data import angle_degrees
from matrix_geomlearn.postprocess import realize_internal_coordinates


def test_realization_matches_bonds_and_angle():
    source = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.25, 0.92, 0.0]])
    bonds = np.array([[0, 1], [0, 2]])
    angles = np.array([[1, 0, 2]])
    corrected, report = realize_internal_coordinates(
        source, bonds, np.array([0.95, 0.95]), angles, np.array([104.5]),
    )
    assert report["solver_success"]
    assert np.max(np.abs(np.linalg.norm(corrected[bonds[:, 0]] - corrected[bonds[:, 1]], axis=1) - 0.95)) < 1e-4
    assert abs(angle_degrees(corrected, 1, 0, 2) - 104.5) < 0.02


def test_realization_preserves_rigid_motion():
    source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    bonds = np.array([[0, 1], [0, 2]])
    angles = np.array([[1, 0, 2]])
    lengths = np.array([1.02, 0.98])
    targets = np.array([92.0])
    original, _ = realize_internal_coordinates(source, bonds, lengths, angles, targets)
    moved, _ = realize_internal_coordinates(source @ rotation.T + 3., bonds, lengths, angles, targets)
    assert np.allclose(moved, original @ rotation.T + 3., atol=1e-7)


def test_linear_carbon_dioxide_ignores_nonphysical_network_angle():
    source = np.array([[-1.14363575, 0., 0.], [0., 0., 0.], [1.14363575, 0., 0.]])
    bonds = np.array([[0, 1], [1, 2]])
    angles = np.array([[0, 1, 2]])
    corrected, report = realize_internal_coordinates(
        source, bonds, np.array([1.15372157, 1.15372157]),
        angles, np.array([183.64659119]),
    )
    assert report["solver_success"]
    assert report["linear_angle_override_count"] == 1
    assert angle_degrees(corrected, 0, 1, 2) > 179.99
    assert report["max_bond_target_deviation_A"] < 1e-4


def test_linear_propadienthione_chain_converges():
    source = np.array([
        [-1.59845720, 0., 0.], [-0.02420298, 0., 0.],
        [1.23416323, 0., 0.], [2.54953827, 0., 0.],
        [3.11549034, -0.92063075, 0.], [3.11549034, 0.92063075, 0.],
    ])
    bonds = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [3, 5]])
    angles = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [2, 3, 5], [4, 3, 5]])
    corrected, report = realize_internal_coordinates(
        source, bonds, np.array([1.57781994, 1.27329481, 1.32994795, 1.08418131, 1.08418131]),
        angles, np.array([178.98583984, 178.08522034, 121.45555115, 121.45555115, 118.34674835]),
    )
    assert report["solver_success"]
    assert report["linear_angle_override_count"] == 2
    assert angle_degrees(corrected, 0, 1, 2) > 179.99
    assert angle_degrees(corrected, 1, 2, 3) > 179.99
    assert report["max_bond_target_deviation_A"] < 0.002
