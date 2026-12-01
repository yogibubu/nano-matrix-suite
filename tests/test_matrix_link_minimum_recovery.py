from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_link.mode_symmetry import (
    analyze_mode_symmetry,
    anharmonic_order_parameter_scan,
    classify_order_parameter_subspace,
    symmetry_inequivalent_order_parameter_directions,
)
from matrix_link.minimum_recovery import (
    FINAL_CARTESIAN_HESSIAN_SCHEMA,
    MinimumRecoveryAttempt,
    MinimumRecoveryBranch,
    MinimumRecoverySettings,
    branches_from_optimizer_result,
    deduplicate_certified_products,
    minimum_mode_branches,
    recover_minimum,
)


def _ci_symmetry():
    from matrix_chem import MolecularSymmetry, SymmetryOperation

    return MolecularSymmetry(
        point_group="Ci",
        operations=(
            SymmetryOperation(
                label="E",
                rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                permutation=(1, 2),
                max_deviation=0.0,
            ),
            SymmetryOperation(
                label="i",
                rotation=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
                permutation=(2, 1),
                max_deviation=0.0,
            ),
        ),
        atom_classes=((1, 2),),
        max_deviation=0.0,
        mean_deviation=0.0,
        supported_subgroups=("C1", "Ci"),
    )


def _d4_symmetry():
    from matrix_chem import MolecularSymmetry, SymmetryOperation

    operations = []
    for power in range(4):
        angle = power * np.pi / 2.0
        rotation = np.asarray(
            (
                (np.cos(angle), -np.sin(angle), 0.0),
                (np.sin(angle), np.cos(angle), 0.0),
                (0.0, 0.0, 1.0),
            )
        )
        operations.append(
            SymmetryOperation(
                label="E" if power == 0 else f"C4z^{power}",
                rotation=tuple(tuple(float(value) for value in row) for row in rotation),
                permutation=(1,),
                max_deviation=0.0,
            )
        )
    for index, angle in enumerate((0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)):
        axis = np.asarray((np.cos(angle), np.sin(angle)))
        reflection2 = 2.0 * np.outer(axis, axis) - np.eye(2)
        reflection = np.eye(3)
        reflection[:2, :2] = reflection2
        operations.append(
            SymmetryOperation(
                label=f"sigma_v_4_{index + 1}",
                rotation=tuple(tuple(float(value) for value in row) for row in reflection),
                permutation=(1,),
                max_deviation=0.0,
            )
        )
    return MolecularSymmetry(
        point_group="D4",
        operations=tuple(operations),
        atom_classes=((1,),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )


def _dinfh_finite_operations():
    from matrix_chem import MolecularSymmetry, SymmetryOperation

    matrices = {
        "E": np.eye(3),
        "C2z^1": np.diag((-1.0, -1.0, 1.0)),
        "sigma_xz": np.diag((1.0, -1.0, 1.0)),
        "sigma_yz": np.diag((-1.0, 1.0, 1.0)),
    }
    return MolecularSymmetry(
        point_group="Dinfh",
        operations=tuple(
            SymmetryOperation(
                label=label,
                rotation=tuple(tuple(float(value) for value in row) for row in matrix),
                permutation=(1,),
                max_deviation=0.0,
            )
            for label, matrix in matrices.items()
        ),
        atom_classes=((1,),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )


def test_finite_two_dimensional_irrep_returns_inequivalent_maximal_isotropy_rays() -> None:
    directions, audit = symmetry_inequivalent_order_parameter_directions(
        _d4_symmetry(),
        np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))),
        np.asarray((1.0,)),
        tolerance=1.0e-8,
    )

    assert len(directions) == 2
    assert all(direction.sign_equivalent for direction in directions)
    assert {direction.orbit_size for direction in directions} == {2}
    assert audit["restricted_character_norm"] == pytest.approx(1.0)
    assert audit["inequivalent_ray_count"] == 2


def test_finite_group_and_accidental_degeneracy_are_distinguished() -> None:
    analysis = classify_order_parameter_subspace(
        _d4_symmetry(),
        np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))),
        tolerance=1.0e-8,
    )
    assert not analysis.reducible
    assert analysis.character_norm == pytest.approx(1.0)
    accidental = classify_order_parameter_subspace(
        replace(_dinfh_finite_operations(), point_group="C2v"),
        np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))),
        tolerance=1.0e-8,
    )
    assert accidental.reducible
    assert accidental.character_norm == pytest.approx(2.0)


def test_anharmonic_order_parameter_scan_reports_directional_minimum() -> None:
    basis = np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)))
    result = anharmonic_order_parameter_scan(
        basis,
        np.asarray((1.0,)),
        np.zeros((1, 3)),
        lambda geometry: float((geometry[0, 0] - 0.05) ** 2 + geometry[0, 1] ** 2),
        radius_angstrom=0.05,
        samples=16,
    )
    assert result["minimum_angle_radians"] == pytest.approx(0.0)
    assert result["minimum_energy_hartree"] == pytest.approx(0.0)


def test_certified_products_are_deduplicated_by_geometry_and_energy() -> None:
    branch = MinimumRecoveryBranch(
        atoms=("H",),
        coordinates_angstrom=np.zeros((1, 3)),
        direction=1,
        mode_index=1,
        frequency_cm=-100.0,
        maximum_atom_displacement_angstrom=0.05,
    )
    result = SimpleNamespace(
        converged=True,
        exact_final_hessian=True,
        final_hessian_index=0,
        final_energy_hartree=-1.0,
        final_coordinates_angstrom=np.zeros((1, 3)),
    )
    attempt = MinimumRecoveryAttempt(branch, Path("input"), Path("run"), result=result)
    duplicate = MinimumRecoveryAttempt(branch, Path("input2"), Path("run2"), result=result)
    groups = deduplicate_certified_products((attempt, duplicate))
    assert len(groups) == 1
    assert groups[0]["size"] == 2


def test_linear_continuous_irrep_returns_one_signed_orbit_representative() -> None:
    directions, audit = symmetry_inequivalent_order_parameter_directions(
        _dinfh_finite_operations(),
        np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))),
        np.asarray((1.0,)),
        tolerance=1.0e-8,
    )

    assert len(directions) == 1
    assert directions[0].sign_equivalent
    assert directions[0].selection_policy == "linear_continuous_axial_orbit"
    assert audit["inequivalent_ray_count"] == 1
    assert audit["representation_source"] == "analytic_linear_axial"


def test_mode_symmetry_retains_nontrivial_isotropy_subgroup() -> None:
    symmetry = _ci_symmetry()
    stretch = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    analysis = analyze_mode_symmetry(symmetry, stretch)

    assert analysis.parent_point_group == "Ci"
    assert analysis.preserving_operation_labels == ("E", "i")
    assert analysis.branch_exchanging_operation_labels == ()
    assert analysis.broken_operation_labels == ()


def test_mode_symmetry_separates_retained_and_branch_exchanging_operations() -> None:
    from matrix_chem import MolecularSymmetry, SymmetryOperation

    matrices = {
        "E": np.eye(3),
        "C2z^1": np.diag((-1.0, -1.0, 1.0)),
        "sigma_xz": np.diag((1.0, -1.0, 1.0)),
        "sigma_yz": np.diag((-1.0, 1.0, 1.0)),
    }
    symmetry = MolecularSymmetry(
        point_group="C2v",
        operations=tuple(
            SymmetryOperation(
                label=label,
                rotation=tuple(tuple(float(value) for value in row) for row in matrix),
                permutation=(1,),
                max_deviation=0.0,
            )
            for label, matrix in matrices.items()
        ),
        atom_classes=((1,),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )

    analysis = analyze_mode_symmetry(symmetry, np.array([[1.0, 0.0, 0.0]]))

    assert analysis.preserving_operation_labels == ("E", "sigma_xz")
    assert analysis.branch_exchanging_operation_labels == ("C2z^1", "sigma_yz")
    assert analysis.broken_operation_labels == ()


def _unstable_h2_hessian() -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    atoms = ("H", "H")
    coordinates = np.array([[-0.37, 0.0, 0.0], [0.37, 0.0, 0.0]])
    stretch = np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    stretch /= np.linalg.norm(stretch)
    hessian = -0.05 * np.outer(stretch, stretch)
    return atoms, coordinates, hessian


def test_minimum_mode_branches_are_bidirectional_and_bounded() -> None:
    atoms, coordinates, hessian = _unstable_h2_hessian()
    settings = MinimumRecoverySettings(
        enabled=True,
        allow_symmetry_lowering=True,
        maximum_atom_displacement_angstrom=0.05,
    )

    branches = minimum_mode_branches(atoms, coordinates, hessian, settings=settings)

    assert tuple(branch.direction for branch in branches) == (-1, 1)
    assert branches[0].mode_index == branches[1].mode_index == 1
    assert branches[0].frequency_cm == pytest.approx(branches[1].frequency_cm)
    assert branches[0].frequency_cm < 0.0
    displacement_minus = branches[0].coordinates_angstrom - coordinates
    displacement_plus = branches[1].coordinates_angstrom - coordinates
    np.testing.assert_allclose(displacement_minus, -displacement_plus, atol=1.0e-14)
    assert np.max(np.linalg.norm(displacement_minus, axis=1)) == pytest.approx(0.05)
    np.testing.assert_allclose(np.mean(displacement_minus, axis=0), 0.0, atol=1.0e-14)


def test_tio2_like_degenerate_bend_generates_one_symmetry_inequivalent_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matrix_qm
    from matrix_chem import atomic_mass
    from matrix_chem.topology.elements import atomic_number

    atoms = ("O", "Ti", "O")
    coordinates = np.asarray(((0.0, 0.0, -1.69), (0.0, 0.0, 0.0), (0.0, 0.0, 1.69)))
    masses = np.asarray([atomic_mass(int(atomic_number(atom) or 0)) for atom in atoms])
    bend_x = np.asarray(
        ((1.0, 0.0, 0.0), (-2.0 * masses[0] / masses[1], 0.0, 0.0), (1.0, 0.0, 0.0))
    )
    bend_y = np.asarray(
        ((0.0, 1.0, 0.0), (0.0, -2.0 * masses[0] / masses[1], 0.0), (0.0, 1.0, 0.0))
    )
    weighted = []
    cartesian = []
    for bend in (bend_x, bend_y):
        mw = (bend * np.sqrt(masses)[:, None]).reshape(-1)
        mw /= np.linalg.norm(mw)
        weighted.append(mw.reshape((3, 3)))
        direction = (mw / np.sqrt(np.repeat(masses, 3))).reshape((3, 3))
        direction /= np.linalg.norm(direction)
        cartesian.append(direction)
    fake_modes = SimpleNamespace(
        frequencies_cm=np.asarray((-413.503, -413.503, 936.0, 945.0)),
        eigenvalues=np.asarray((-0.01, -0.01, 0.05, 0.06)),
        mass_weighted_modes=np.asarray(weighted + [np.zeros((3, 3)), np.zeros((3, 3))]),
        cartesian_directions=np.asarray(cartesian + [np.zeros((3, 3)), np.zeros((3, 3))]),
    )
    monkeypatch.setattr(
        matrix_qm, "cartesian_normal_modes_from_hessian", lambda *_a, **_k: fake_modes
    )
    symmetry = _dinfh_finite_operations()
    symmetry = replace(
        symmetry,
        operations=tuple(
            replace(operation, permutation=(1, 2, 3)) for operation in symmetry.operations
        ),
        atom_classes=((1, 3), (2,)),
    )
    branches = minimum_mode_branches(
        atoms,
        coordinates,
        np.eye(9),
        settings=MinimumRecoverySettings(
            enabled=True,
            allow_symmetry_lowering=True,
        ),
        symmetry=symmetry,
    )

    assert len(branches) == 1
    assert branches[0].direction == 1
    assert branches[0].mode_indices == (1, 2)
    assert branches[0].sign_equivalent
    assert branches[0].selection_policy == "linear_continuous_axial_orbit"
    displacement = branches[0].coordinates_angstrom - coordinates
    assert np.max(np.linalg.norm(displacement, axis=1)) == pytest.approx(0.05)


def test_minimum_mode_branches_require_explicit_authorization() -> None:
    atoms, coordinates, hessian = _unstable_h2_hessian()

    with pytest.raises(PermissionError, match="enabled=True"):
        minimum_mode_branches(
            atoms,
            coordinates,
            hessian,
            settings=MinimumRecoverySettings(allow_symmetry_lowering=True),
        )
    with pytest.raises(PermissionError, match="allow_symmetry_lowering=True"):
        minimum_mode_branches(
            atoms,
            coordinates,
            hessian,
            settings=MinimumRecoverySettings(enabled=True),
        )


def test_branches_from_optimizer_result_validates_exact_hessian_artifact(
    tmp_path: Path,
) -> None:
    atoms, coordinates, hessian = _unstable_h2_hessian()
    artifact = tmp_path / "final_cartesian_hessian.json"
    artifact.write_text(
        json.dumps(
            {
                "schema": FINAL_CARTESIAN_HESSIAN_SCHEMA,
                "atoms": list(atoms),
                "coordinates_angstrom": coordinates.tolist(),
                "gradient_hartree_per_bohr": [0.0] * 6,
                "hessian": hessian.tolist(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    result = SimpleNamespace(
        settings=SimpleNamespace(stationary_point="minimum"),
        exact_final_hessian=True,
        final_cartesian_hessian_path=artifact,
        atoms=atoms,
        final_coordinates_angstrom=coordinates,
    )

    branches = branches_from_optimizer_result(
        result,
        settings=MinimumRecoverySettings(
            enabled=True,
            allow_symmetry_lowering=True,
        ),
    )

    assert len(branches) == 2


def test_branches_from_optimizer_result_rejects_nonminimum_and_approximate_results() -> None:
    atoms, coordinates, _hessian = _unstable_h2_hessian()
    settings = MinimumRecoverySettings(
        enabled=True,
        allow_symmetry_lowering=True,
    )
    transition_state = SimpleNamespace(
        settings=SimpleNamespace(stationary_point="transition_state"),
        exact_final_hessian=True,
        final_cartesian_hessian_path=Path("unused.json"),
        atoms=atoms,
        final_coordinates_angstrom=coordinates,
    )
    approximate = SimpleNamespace(
        settings=SimpleNamespace(stationary_point="minimum"),
        exact_final_hessian=False,
        final_cartesian_hessian_path=None,
        atoms=atoms,
        final_coordinates_angstrom=coordinates,
    )

    with pytest.raises(ValueError, match="LINK minimum result"):
        branches_from_optimizer_result(transition_state, settings=settings)
    with pytest.raises(ValueError, match="exact final Cartesian Hessian"):
        branches_from_optimizer_result(approximate, settings=settings)


def test_minimum_mode_branches_reject_stable_hessian() -> None:
    atoms, coordinates, hessian = _unstable_h2_hessian()
    with pytest.raises(ValueError, match="no qualifying negative mode"):
        minimum_mode_branches(
            atoms,
            coordinates,
            -hessian,
            settings=MinimumRecoverySettings(
                enabled=True,
                allow_symmetry_lowering=True,
            ),
        )


def test_recover_minimum_runs_both_branches_and_selects_lowest_certified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import matrix_link.optimizer as optimizer_module
    import matrix_chem
    import matrix_oracle
    import matrix_smith

    atoms, coordinates, hessian = _unstable_h2_hessian()
    artifact = tmp_path / "final_cartesian_hessian.json"
    artifact.write_text(
        json.dumps(
            {
                "schema": FINAL_CARTESIAN_HESSIAN_SCHEMA,
                "atoms": list(atoms),
                "coordinates_angstrom": coordinates.tolist(),
                "gradient_hartree_per_bohr": [0.0] * 6,
                "hessian": hessian.tolist(),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    @dataclass(frozen=True)
    class FakeOptimizerSettings:
        stationary_point: str = "minimum"
        compute_final_hessian: bool = True
        require_exact_final_hessian: bool = True
        symmetry_lowered_branch_all_irreps: bool = False
        resume: bool = False

    source_summary = tmp_path / "source-summary.json"
    source_summary.write_text("{}\n", encoding="utf-8")
    source_result = SimpleNamespace(
        settings=FakeOptimizerSettings(),
        exact_final_hessian=True,
        final_cartesian_hessian_path=artifact,
        final_hessian_index=1,
        final_frequencies_cm=(-100.0,),
        atoms=atoms,
        final_coordinates_angstrom=coordinates,
        summary_path=source_summary,
    )

    def fake_materialize(_source, target, _atoms, _coordinates, **_kwargs):
        Path(target).write_text("2\nbranch\nH 0 0 0\nH 1 0 0\n", encoding="utf-8")
        return Path(target)

    optimized_directions: list[int] = []
    retained_groups: list[str] = []

    def fake_optimize(xyzin_path, **_kwargs):
        direction = -1 if "branch-minus" in str(xyzin_path) else 1
        optimized_directions.append(direction)
        return SimpleNamespace(
            converged=True,
            exact_final_hessian=True,
            final_hessian_index=0,
            final_energy_hartree=-1.1 if direction < 0 else -1.0,
            summary_path=Path(_kwargs["run_dir"]) / "optimizer_summary.json",
        )

    monkeypatch.setattr(matrix_oracle, "materialize_optimization_chart_artifact", fake_materialize)
    monkeypatch.setattr(matrix_chem, "read_molecular_symmetry", lambda *_a, **_k: _ci_symmetry())

    def fake_sycart(_path):
        retained_groups.append("Ci")
        return SimpleNamespace(vectors=((1.0,),), point_group="Ci", irreps=("Ag",))

    monkeypatch.setattr(matrix_smith, "write_sycart_build_section", fake_sycart)
    coordinate_calls: list[dict[str, object]] = []

    def fake_coordinate_model(*_args, **kwargs):
        coordinate_calls.append(kwargs)
        return object()

    monkeypatch.setattr(optimizer_module, "coordinate_model_from_xyzin", fake_coordinate_model)
    monkeypatch.setattr(
        optimizer_module,
        "optimizer_hessian_from_cartesian",
        lambda *_a, **_k: np.eye(1),
    )
    monkeypatch.setattr(optimizer_module, "optimize_geometry", fake_optimize)
    monkeypatch.setattr(
        optimizer_module,
        "optimizer_result_to_json",
        lambda result: {"final_energy_hartree": result.final_energy_hartree},
    )

    recovery = recover_minimum(
        tmp_path / "source.xyzin",
        source_result,
        run_dir=tmp_path / "recovery",
        settings=MinimumRecoverySettings(
            enabled=True,
            allow_symmetry_lowering=True,
        ),
    )

    assert optimized_directions == [-1, 1]
    assert retained_groups == ["Ci", "Ci"]
    assert all(call["kind"] == "sycart" for call in coordinate_calls)
    assert all(call["task_regime"] == "SYMMETRY_LOWERED_BRANCH" for call in coordinate_calls)
    assert recovery.certified
    assert recovery.selected_attempt is not None
    assert recovery.selected_attempt.branch.direction == -1
    payload = json.loads(recovery.summary_path.read_text(encoding="utf-8"))
    assert payload["certified"] is True
    assert payload["selected_direction"] == -1
    assert payload["attempts"][0]["parent_point_group"] == "Ci"
    assert payload["attempts"][0]["retained_point_group"] == "Ci"
