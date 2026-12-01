from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import SymmetryOperation
from matrix_rovib import (
    build_lock_surface_from_esalc_scan,
    derive_oracle_lam_grid_actions,
    gf_torsion_periodicities,
)


def test_oracle_grid_action_is_derived_in_dvr_frame_order(tmp_path, monkeypatch):
    import matrix_chem

    operation = SymmetryOperation(
        "E", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1, 2, 3, 4), 0.0,
    )
    monkeypatch.setattr(
        matrix_chem, "read_molecular_symmetry",
        lambda _path: SimpleNamespace(point_group="C1", operations=(operation,)),
    )
    oracle = tmp_path / "oracle.xyzin"
    oracle.write_text("placeholder\n", encoding="utf-8")
    frames = (
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 1.0]]),
        np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.3, 1.0]]),
    )
    trajectory = tmp_path / "grid.xyz"
    with trajectory.open("w", encoding="utf-8") as handle:
        for frame in frames:
            handle.write("4\nframe\n")
            for symbol, xyz in zip(("C", "H", "H", "H"), frame, strict=True):
                handle.write(f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}\n")

    result = derive_oracle_lam_grid_actions(
        oracle, trajectory, masses_amu=(12.0, 1.0, 1.0, 1.0)
    )

    assert result.operation_labels == ("E",)
    np.testing.assert_array_equal(result.actions[0], np.eye(2))
    assert result.maximum_rmsd_angstrom == (pytest.approx(0.0, abs=1.0e-12),)


def test_grid_action_rejects_symmetry_that_leaves_sampled_grid(tmp_path, monkeypatch):
    import matrix_chem

    operations = (
        SymmetryOperation(
            "E", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2, 3, 4), 0.0,
        ),
        SymmetryOperation(
            "C2z", ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 3, 2, 4), 0.0,
        ),
    )
    monkeypatch.setattr(
        matrix_chem, "read_molecular_symmetry",
        lambda _path: SimpleNamespace(point_group="C2", operations=operations),
    )
    oracle = tmp_path / "oracle.xyzin"
    oracle.write_text("placeholder\n", encoding="utf-8")
    frame = np.array([[0.1, 0.2, 0.0], [1.2, 0.1, 0.0], [0.0, 1.0, 0.2], [0.2, 0.3, 1.0]])
    trajectory = tmp_path / "grid.xyz"
    with trajectory.open("w", encoding="utf-8") as handle:
        handle.write("4\nframe\n")
        for symbol, xyz in zip(("C", "H", "H", "H"), frame, strict=True):
            handle.write(f"{symbol} {xyz[0]} {xyz[1]} {xyz[2]}\n")

    with pytest.raises(ValueError, match="outside the sampled grid"):
        derive_oracle_lam_grid_actions(
            oracle, trajectory, masses_amu=(12.0, 1.0, 1.0, 1.0)
        )


def test_gf_periodicity_requires_unambiguous_coordinate_name(monkeypatch):
    import matrix_gf

    rows = (
        SimpleNamespace(name="phi1", identifier="LAM_1", periodicity=3),
        SimpleNamespace(name="phi2", identifier="LAM_2", periodicity=2),
    )
    monkeypatch.setattr(
        matrix_gf, "read_gf_ped_section",
        lambda _path: SimpleNamespace(large_amplitude_dvr_plan=rows),
    )

    assert gf_torsion_periodicities("unused.xyzin", ("phi1", "LAM_2")) == (3, 2)
    with pytest.raises(ValueError, match="exactly one torsion"):
        gf_torsion_periodicities("unused.xyzin", ("missing",))


def test_oracle_group_and_rotation_action_are_generated_without_group_input():
    from matrix_rovib.oracle_lock_symmetry import (
        _finite_group_from_oracle,
        _rotational_actions,
    )

    operations = (
        SymmetryOperation(
            "E", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2), 0.0,
        ),
        SymmetryOperation(
            "C2z", ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            (2, 1), 0.0,
        ),
    )
    matrices = tuple(np.asarray(item.rotation) for item in operations)
    group = _finite_group_from_oracle("C2", operations, matrices)
    rotations = _rotational_actions(group, matrices, (0, 1, 2), "Ir")

    assert group.name == "ORACLE:C2"
    assert tuple(rotations) == (0, 1, 2)
    for J, representation in rotations.items():
        assert len(representation) == 2
        np.testing.assert_allclose(
            representation[1] @ representation[1], np.eye(2 * J + 1), atol=1.0e-14
        )


def test_automatic_rotational_action_keeps_inversion_parity():
    from matrix_rovib.oracle_lock_symmetry import (
        _finite_group_from_oracle,
        _rotational_actions,
    )

    operations = (
        SymmetryOperation(
            "E", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (1, 2), 0.0,
        ),
        SymmetryOperation(
            "i", ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
            (2, 1), 0.0,
        ),
    )
    matrices = tuple(np.asarray(item.rotation) for item in operations)
    group = _finite_group_from_oracle("Ci", operations, matrices)
    rotations = _rotational_actions(group, matrices, (0, 1, 2), "Ir")

    for J, representation in rotations.items():
        np.testing.assert_allclose(
            representation[1], (-1) ** J * np.eye(2 * J + 1), atol=1.0e-14
        )


def test_esalc_handoff_passes_gf_periodicities_to_lock_surface(monkeypatch):
    import matrix_dvr
    import matrix_gf

    rows = (
        SimpleNamespace(name="phi1", identifier="LAM_1", periodicity=3),
        SimpleNamespace(name="phi2", identifier="LAM_2", periodicity=2),
    )
    monkeypatch.setattr(
        matrix_gf, "read_gf_ped_section",
        lambda _path: SimpleNamespace(large_amplitude_dvr_plan=rows),
    )
    captured = {}
    sentinel = object()

    def build_surface(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(matrix_dvr, "lam_rotation_surface_from_scan_files", build_surface)
    result = build_lock_surface_from_esalc_scan(
        "surface.csv", "grid.xyz", ("phi1", "phi2"), periodic=(True, True),
        gf_ped_xyz="oracle.xyzin",
    )

    assert result is sentinel
    assert captured["kwargs"]["lam_symmetry_orders"] == (3, 2)
    assert captured["kwargs"]["torsional_symmetry_order"] == 3
