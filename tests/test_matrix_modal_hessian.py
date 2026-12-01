from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import MolecularGeometry
from matrix_link import (
    NORMAL_MODE_BASIS_PROTOCOL,
    classify_modal_stencils,
    modal_hessian_convergence_diagnostics,
    modal_hessian_from_energies,
    plan_modal_hessian,
    totally_symmetric_mode_indices,
)
from matrix_qm import NormalModesSection, write_normal_modes_section
from matrix_link.modal_hessian import _symmetry_transform_cartesian


def _planar_cs_geometry() -> MolecularGeometry:
    return MolecularGeometry(
        atoms=("C", "O", "H"),
        coordinates_angstrom=np.asarray(((0.0, 0.0, 0.0), (1.23, 0.0, 0.0), (-0.41, 1.07, 0.0))),
    )


def _orthonormal_probe_modes() -> np.ndarray:
    modes = np.zeros((3, 9))
    modes[0, 0] = 1.0  # in-plane: +Q and -Q are distinct
    modes[1, 4] = 1.0  # in-plane: +Q and -Q are distinct
    modes[2, 8] = 1.0  # out-of-plane: reflection maps +Q onto -Q
    return modes


def test_modal_stencil_classification_is_independent_of_mode_order() -> None:
    geometry = _planar_cs_geometry()
    modes = _orthonormal_probe_modes()

    direct, point_group, operation_count = classify_modal_stencils(geometry, modes)
    permuted, permuted_group, permuted_count = classify_modal_stencils(geometry, modes[[2, 0, 1]])

    assert point_group == permuted_group == "Cs"
    assert operation_count == permuted_count == 2
    assert [item.stencil for item in direct] == [
        "central",
        "central",
        "symmetry-one-sided",
    ]
    assert [item.stencil for item in permuted] == [
        "symmetry-one-sided",
        "central",
        "central",
    ]
    assert direct[2].symmetry_operation is not None
    assert direct[2].parity_residual < 1.0e-12
    np.testing.assert_allclose(
        _symmetry_transform_cartesian(modes[2], direct[2]),
        -modes[2],
        atol=1.0e-12,
        rtol=0.0,
    )


def test_modal_plan_freezes_parity_before_qm_inputs_are_generated(tmp_path: Path) -> None:
    geometry = _planar_cs_geometry()
    source = tmp_path / "probe.xyzin"
    lines = ["3", "Cs parity probe"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(geometry.atoms, geometry.coordinates_angstrom, strict=True)
    )
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_normal_modes_section(
        source,
        NormalModesSection(
            frequencies_cm=(100.0, 200.0, 300.0),
            modes=_orthonormal_probe_modes(),
            source="unit-test",
        ),
    )

    plan, _modes, _masses = plan_modal_hessian(source, step_sqrt_amu_bohr=0.10)

    keys = {point.key for point in plan.points}
    assert plan.point_group == "Cs"
    assert plan.normal_mode_basis_protocol == NORMAL_MODE_BASIS_PROTOCOL
    assert plan.to_json()["normal_mode_basis_protocol"] == NORMAL_MODE_BASIS_PROTOCOL
    assert "q001-minus" in keys
    assert "q002-minus" in keys
    assert "q003-minus" not in keys
    assert "q003-plus" in keys
    assert plan.to_json()["mode_stencils"][2]["stencil"] == "symmetry-one-sided"


def test_modal_plan_can_acquire_only_the_totally_symmetric_block(tmp_path: Path) -> None:
    geometry = _planar_cs_geometry()
    source = tmp_path / "totally-symmetric.xyzin"
    lines = ["3", "Cs totally symmetric modal probe"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(geometry.atoms, geometry.coordinates_angstrom, strict=True)
    )
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    modes = _orthonormal_probe_modes()
    write_normal_modes_section(
        source,
        NormalModesSection(
            frequencies_cm=(100.0, 200.0, 300.0),
            modes=modes,
            source="unit-test",
        ),
    )

    assert totally_symmetric_mode_indices(geometry, modes) == (0, 1)
    plan, _modes, _masses = plan_modal_hessian(
        source,
        step_sqrt_amu_bohr=0.10,
        totally_symmetric_only=True,
    )

    keys = {point.key for point in plan.points}
    assert plan.mode_count == 3
    assert plan.active_mode_indices == (0, 1)
    assert plan.mode_subspace == "totally_symmetric"
    assert "q001-plus" in keys
    assert "q002-plus" in keys
    assert not any(key.startswith("q003-") for key in keys)


def test_totally_symmetric_mode_selection_accepts_diagonalization_roundoff() -> None:
    geometry = _planar_cs_geometry()
    modes = _orthonormal_probe_modes()
    modes[0] = modes[0] + 2.0e-7 * modes[2]
    modes[0] /= np.linalg.norm(modes[0])

    assert totally_symmetric_mode_indices(geometry, modes) == (0, 1)


def test_one_sided_energy_curvature_uses_symmetry_factor_two(tmp_path: Path) -> None:
    geometry = _planar_cs_geometry()
    source = tmp_path / "probe.xyzin"
    lines = ["3", "Cs curvature probe"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(geometry.atoms, geometry.coordinates_angstrom, strict=True)
    )
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_normal_modes_section(
        source,
        NormalModesSection(
            frequencies_cm=(100.0, 200.0, 300.0),
            modes=_orthonormal_probe_modes(),
            source="unit-test",
        ),
    )
    plan, _modes, _masses = plan_modal_hessian(source, step_sqrt_amu_bohr=0.10)
    step = 0.10
    target = (0.2, 0.3, 0.4)
    energies = {"center": -100.0}
    for index, curvature in enumerate(target, start=1):
        energies[f"q{index:03d}-plus"] = -100.0 + 0.5 * curvature * step**2
        if f"q{index:03d}-minus" in {point.key for point in plan.points}:
            energies[f"q{index:03d}-minus"] = -100.0 + 0.5 * curvature * step**2

    hessian = modal_hessian_from_energies(plan, energies)

    np.testing.assert_allclose(np.diag(hessian), np.asarray(target), atol=2.0e-12)


def test_linear_molecule_uses_the_complete_3n_minus_5_mode_space(tmp_path: Path) -> None:
    source = tmp_path / "hcn.xyzin"
    source.write_text(
        "3\nlinear HCN\nH 0 0 -1.0\nC 0 0 0.0\nN 0 0 1.2\n",
        encoding="utf-8",
    )
    modes = np.zeros((4, 9))
    for index in range(4):
        modes[index, index] = 1.0
    write_normal_modes_section(
        source,
        NormalModesSection(
            frequencies_cm=(100.0, 200.0, 300.0, 400.0),
            modes=modes,
            source="linear-unit-test",
        ),
    )

    plan, _modes, _masses = plan_modal_hessian(source)

    assert plan.mode_count == 4
    assert plan.linear_molecule is True


def test_adaptive_modal_step_uses_curvature_formula_and_explicit_floor(
    tmp_path: Path,
) -> None:
    geometry = _planar_cs_geometry()
    source = tmp_path / "adaptive.xyzin"
    lines = ["3", "adaptive modal probe"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(geometry.atoms, geometry.coordinates_angstrom, strict=True)
    )
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_normal_modes_section(
        source,
        NormalModesSection(
            frequencies_cm=(100.0, 200.0, 300.0),
            modes=_orthonormal_probe_modes(),
            source="adaptive-unit-test",
        ),
    )

    plan, _modes, _masses = plan_modal_hessian(
        source,
        curvatures_hartree_per_q2=(0.2, -0.2, 0.2),
        curvature_floor_hartree_per_q2=0.01,
        curvature_source="lower-level-test-Hessian",
    )

    assert plan.step_policy == "curvature_energy_and_cartesian_cap"
    assert plan.curvature_source == "lower-level-test-Hessian"
    np.testing.assert_allclose(
        plan.steps_sqrt_amu_bohr,
        np.full(3, np.sqrt(2.0e-4 / 0.2)),
    )
    with pytest.raises(ValueError, match="curvature floor"):
        plan_modal_hessian(
            source,
            curvatures_hartree_per_q2=(0.2, 0.2, 0.2),
        )


def test_modal_hessian_convergence_diagnostics_use_two_and_five_percent_gates() -> None:
    reference = np.diag([1.0, 2.0, 3.0])

    accepted = modal_hessian_convergence_diagnostics(reference * 1.01, reference)
    warning = modal_hessian_convergence_diagnostics(reference * 1.03, reference)
    refine = modal_hessian_convergence_diagnostics(reference * 1.08, reference)

    assert accepted.status == "accepted"
    assert warning.status == "warning"
    assert refine.status == "refine_or_fail"
