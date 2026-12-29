import numpy as np
import pytest
from pathlib import Path

from matrix_cypher.structural import conformer_rmsd, reduce_structural_ensemble


def _tetrahedron() -> np.ndarray:
    a, b, c = np.array([1, 0, 0.0]), np.array([0.5, 0.8660254, 0]), np.array([0.5, 0.2886751, 0.8164966])
    return 2.9 * np.array(
        [i * a + j * b + k * c for i in range(4) for j in range(4 - i) for k in range(4 - i - j)]
    )


def _scrambled(x, rng, mirror=False):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    y = x[rng.permutation(len(x))] @ q.T + rng.normal(size=3)
    return y * np.array([1, 1, -1.0]) if mirror else y


def _rmsd(x, y):
    n = len(x)
    return conformer_rmsd(
        {"atoms": ["Ag"] * n, "coordinates_angstrom": x},
        {"atoms": ["Ag"] * n, "coordinates_angstrom": y},
        atom_indices=range(1, n + 1),
        equivalent_atom_groups=[list(range(1, n + 1))],
    )


@pytest.mark.parametrize("noise", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("mirror", [False, True])
def test_relabelled_rotated_cluster_is_the_same(noise, mirror):
    rng = np.random.default_rng(3)
    for _ in range(10):
        x = _tetrahedron() + rng.normal(scale=noise, size=(20, 3))
        assert _rmsd(x, _scrambled(x, rng, mirror)) < 1e-6


def test_small_distortion_and_different_isomer_are_distinguished():
    rng = np.random.default_rng(5)
    x = _tetrahedron()
    close = _scrambled(x + rng.normal(scale=0.03, size=x.shape), rng)
    assert _rmsd(x, close) < 0.1
    moved = x.copy()
    moved[0] = moved[-1] + np.array([0, 0, 2.8])
    assert _rmsd(x, _scrambled(moved, rng)) > 0.35
    reduced = reduce_structural_ensemble(
        ["Ag"] * 20,
        np.array([x, _scrambled(x, rng), moved]),
        [0.0, 0.0, 1.0],
        equivalent_atom_groups=[list(range(1, 21))],
    )
    assert reduced


def test_ag20_fixture_equivalent_poses_are_recognized_without_manual_groups():
    from matrix_chem import read_xyz_atoms_coords

    path = Path(__file__).parent / "fixtures/gupta_angular_current/Ag20_Td.xyz"
    atoms, x, _comment = read_xyz_atoms_coords(path)
    rng = np.random.default_rng(42)
    frames = [x]
    reference = {"atoms": atoms, "coordinates_angstrom": x}
    for _ in range(8):
        y = _scrambled(x, rng)
        assert conformer_rmsd(reference, {"atoms": atoms, "coordinates_angstrom": y}) < 1e-10
        frames.append(y)
    reduced = reduce_structural_ensemble(atoms, np.asarray(frames), np.zeros(len(frames)))
    assert len(reduced.representative_indices) == 1
    assert reduced.populations.tolist() == [len(frames)]
    moved = x.copy()
    moved[0] += [1.5, 0., 0.]
    assert conformer_rmsd(reference, {"atoms": atoms, "coordinates_angstrom": moved}) > 0.1


def test_nearly_symmetric_small_cluster_uses_the_same_frame_resolution():
    x = np.array([[0., 0., 0.], [2.901, 0., 0.], [1.449, 2.510, 0.]])
    rng = np.random.default_rng(17)
    y = _scrambled(x + rng.normal(scale=.002, size=x.shape), rng)
    assert conformer_rmsd(
        {"atoms": ["Ag"] * 3, "coordinates_angstrom": x},
        {"atoms": ["Ag"] * 3, "coordinates_angstrom": y},
    ) < .01


def test_sentinel_archive_merges_ag20_symmetry_equivalent_poses(tmp_path):
    import json
    from matrix_chem import read_xyz_atoms_coords
    from matrix_sentinel import PointEvaluation
    from matrix_sentinel.archive import update_objective_archives

    path = Path(__file__).parent / "fixtures/gupta_angular_current/Ag20_Td.xyz"
    atoms, x, _comment = read_xyz_atoms_coords(path)
    rng = np.random.default_rng(42)
    points = []
    evaluations = []
    for i in range(8):
        point_id = f"pose-{i}"
        points.append({
            "point_id": point_id,
            "cartesian": {"atoms": list(atoms), "coordinates_angstrom": _scrambled(x, rng).tolist()},
        })
        evaluations.append(PointEvaluation(point_id, -1.0, physical_energy_hartree=-1.0))
    update_objective_archives(
        tmp_path, {"run_id": "ag20", "transaction_id": "ag20:0", "points": points},
        evaluations, config={},
    )
    archive = json.loads((tmp_path / "conformer_archive.json").read_text())
    assert len(archive["conformers"]) == 1
    assert archive["conformers"][0]["occurrences"] == 8
