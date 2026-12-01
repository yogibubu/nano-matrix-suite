from __future__ import annotations

import numpy as np
import pytest

from matrix_link import (
    CartesianEvaluation,
    FragmentModelCorrection,
    HydrogenLinkAtom,
    QMBackendTerm,
    QMScanBackend,
    ResidentCappedSubtractiveSession,
    OptimizerCoordinateModel,
    align_cartesian_hessian_to_reference,
    assemble_fragment_oniom_evaluation,
    assemble_fragment_oniom_from_xyzin,
    assemble_fragment_optimizer_hessian_blocks,
    build_hydrogen_capped_fragment,
    fragment_oniom_optimizer_hessian,
    symmetric_two_oniom_geometry_seed,
    symmetric_two_oniom_hessian_seed,
)


def _quadratic(label, x, constant, linear, hessian):
    vector = np.asarray(x, dtype=float)
    force = np.asarray(linear, dtype=float)
    matrix = np.asarray(hessian, dtype=float)
    return CartesianEvaluation(
        energy_hartree=constant + force @ vector + 0.5 * vector @ matrix @ vector,
        gradient_hartree_per_bohr=force + matrix @ vector,
        hessian_hartree_per_bohr2=matrix,
        label=label,
    )


def test_fragment_oniom_assembles_energy_gradient_and_hessian_by_inclusion_exclusion():
    x = np.arange(6, dtype=float) / 10.0
    full_h = np.diag(np.arange(1, 7, dtype=float))
    full_h[0, 3] = full_h[3, 0] = 0.4
    low_full = _quadratic("L(full)", x, 10.0, np.ones(6), full_h)
    x1, x2 = x[:3], x[3:]
    low1 = _quadratic("L(F1)", x1, 2.0, np.ones(3), np.eye(3))
    high1 = _quadratic("H(F1)", x1, 5.0, 2.0 * np.ones(3), 3.0 * np.eye(3))
    low2 = _quadratic("L(F2)", x2, 3.0, np.ones(3), 2.0 * np.eye(3))
    high2 = _quadratic("H(F2)", x2, 7.0, -np.ones(3), 5.0 * np.eye(3))

    result = assemble_fragment_oniom_evaluation(
        low_full,
        (
            FragmentModelCorrection("F001", (0,), high1, low1),
            FragmentModelCorrection("F002", (1,), high2, low2),
        ),
        natoms=2,
    )

    assert result.energy_hartree == pytest.approx(
        low_full.energy_hartree
        + high1.energy_hartree
        - low1.energy_hartree
        + high2.energy_hartree
        - low2.energy_hartree
    )
    expected_gradient = low_full.gradient_hartree_per_bohr.copy()
    expected_gradient[:3] += high1.gradient_hartree_per_bohr - low1.gradient_hartree_per_bohr
    expected_gradient[3:] += high2.gradient_hartree_per_bohr - low2.gradient_hartree_per_bohr
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, expected_gradient)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2[:3, :3], full_h[:3, :3] + 2 * np.eye(3))
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2[3:, 3:], full_h[3:, 3:] + 3 * np.eye(3))
    assert result.hessian_hartree_per_bohr2[0, 3] == pytest.approx(0.4)


def test_fragment_oniom_requires_nonoverlapping_complete_partition():
    zero6 = CartesianEvaluation(0.0, np.zeros(6), np.eye(6))
    zero3 = CartesianEvaluation(0.0, np.zeros(3), np.eye(3))
    correction = FragmentModelCorrection("F001", (0,), zero3, zero3)

    with pytest.raises(ValueError, match="do not cover"):
        assemble_fragment_oniom_evaluation(zero6, (correction,), natoms=2)
    with pytest.raises(ValueError, match="overlap"):
        assemble_fragment_oniom_evaluation(
            zero6,
            (correction, FragmentModelCorrection("F002", (0,), zero3, zero3)),
            natoms=2,
            require_partition=False,
        )


def test_hydrogen_link_atom_geometry_and_derivatives_project_to_boundary_atoms():
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.54, 0.0, 0.0)))
    capped = build_hydrogen_capped_fragment(
        ("C", "C"),
        coordinates,
        model_atom_indices=(0,),
        covalent_bonds=((0, 1),),
    )
    assert capped.atoms == ("C", "H")
    assert len(capped.link_atoms) == 1
    link = capped.link_atoms[0]
    assert link.scale == pytest.approx(0.723)
    np.testing.assert_allclose(
        capped.coordinates_angstrom[1],
        (1.0 - link.scale) * coordinates[0] + link.scale * coordinates[1],
    )

    low_full = CartesianEvaluation(0.0, np.zeros(6), np.zeros((6, 6)))
    low_fragment = CartesianEvaluation(0.0, np.zeros(6), np.zeros((6, 6)))
    local_gradient = np.zeros(6)
    local_gradient[3] = 2.0
    local_hessian = np.zeros((6, 6))
    local_hessian[3, 3] = 4.0
    high_fragment = CartesianEvaluation(1.0, local_gradient, local_hessian)
    result = assemble_fragment_oniom_evaluation(
        low_full,
        (
            FragmentModelCorrection(
                "parameterized-domain",
                (0,),
                high_fragment,
                low_fragment,
                link_atoms=(HydrogenLinkAtom(0, 1, link.scale),),
            ),
        ),
        natoms=2,
        require_partition=False,
    )
    assert result.energy_hartree == pytest.approx(1.0)
    assert result.gradient_hartree_per_bohr[0] == pytest.approx(2.0 * (1.0 - link.scale))
    assert result.gradient_hartree_per_bohr[3] == pytest.approx(2.0 * link.scale)
    assert result.hessian_hartree_per_bohr2[0, 3] == pytest.approx(
        4.0 * link.scale * (1.0 - link.scale)
    )


def test_resident_capped_subtractive_session_evaluates_all_three_internal_terms():
    class _Calculator:
        def __init__(self, energy: float, gradient_value: float):
            self.energy = energy
            self.gradient_value = gradient_value
            self.calls = 0

        def evaluate(self, coordinates):
            self.calls += 1
            size = np.asarray(coordinates).size
            return type(
                "Evaluation",
                (),
                {
                    "energy_hartree": self.energy,
                    "gradient_hartree_per_bohr": np.full(size, self.gradient_value),
                },
            )()

    low_real = _Calculator(10.0, 1.0)
    high_model = _Calculator(5.0, 3.0)
    low_model = _Calculator(2.0, 2.0)
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.54, 0.0, 0.0)))
    session = ResidentCappedSubtractiveSession(
        ("C", "C"),
        coordinates,
        model_atom_indices=(0,),
        covalent_bonds=((0, 1),),
        low_real_calculator=low_real,
        high_model_calculator=high_model,
        low_model_calculator=low_model,
    )
    evaluation = session.evaluate(coordinates)

    assert evaluation.energy_hartree == pytest.approx(13.0)
    assert evaluation.link_atom_count == 1
    assert low_real.calls == high_model.calls == low_model.calls == 1
    assert evaluation.gradient_hartree_per_bohr.shape == (6,)
    # Six unit low-real components plus six projected unit corrections; each
    # affine H component conserves its complete force across the cut bond.
    assert np.sum(evaluation.gradient_hartree_per_bohr) == pytest.approx(12.0)


def test_capped_subtractive_backend_has_an_explicit_three_term_contract():
    matrix_gfn2 = QMScanBackend(name="matrix_gfn2")
    gfnff = QMScanBackend(name="gfnff", force_field="field.json")
    backend = QMScanBackend(
        name="capped_subtractive",
        oniom_high_atoms=(0,),
        topology_bonds=((0, 1),),
        composite_terms=(
            QMBackendTerm("low_real", 1.0, matrix_gfn2),
            QMBackendTerm("high_model", 1.0, gfnff),
            QMBackendTerm("low_model", -1.0, matrix_gfn2),
        ),
    )

    assert backend.composite_terms[1].backend.name == "gfnff"


def test_symmetric_two_job_seed_selects_qm_blocks_and_averages_only_cross_block():
    first = np.arange(36, dtype=float).reshape(6, 6)
    first = first + first.T
    second = 100.0 + np.arange(36, dtype=float).reshape(6, 6)
    second = second + second.T

    seed = symmetric_two_oniom_hessian_seed(
        first,
        second,
        fragment_one_atoms=(0,),
        fragment_two_atoms=(1,),
        natoms=2,
    )

    np.testing.assert_allclose(seed[:3, :3], first[:3, :3])
    np.testing.assert_allclose(seed[3:, 3:], second[3:, 3:])
    np.testing.assert_allclose(seed[:3, 3:], 0.5 * (first[:3, 3:] + second[:3, 3:]))
    np.testing.assert_allclose(seed, seed.T)


def test_fragment_oniom_cartesian_hessian_transforms_to_optimizer_coordinates():
    cartesian = np.diag(np.arange(1, 7, dtype=float))
    evaluation = assemble_fragment_oniom_evaluation(
        CartesianEvaluation(0.0, np.zeros(6), cartesian),
        (),
        natoms=2,
        require_partition=False,
    )
    directions = np.zeros((2, 6))
    directions[0, 0] = 1.0
    directions[1, 4] = 2.0
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("q1", "q2"),
        directions_angstrom=directions,
        metric_diagonal=np.ones(2),
    )

    transformed = fragment_oniom_optimizer_hessian(evaluation, model)

    from matrix_link import ANGSTROM_TO_BOHR

    assert transformed[0, 0] == pytest.approx(1.0 * ANGSTROM_TO_BOHR**2)
    assert transformed[1, 1] == pytest.approx(5.0 * 4.0 * ANGSTROM_TO_BOHR**2)
    assert transformed[0, 1] == pytest.approx(0.0)


def test_fragment_oniom_consumes_shared_fragment_contract(tmp_path):
    xyzin = tmp_path / "complex.xyzin"
    xyzin.write_text(
        "\n".join(
            [
                "2",
                "two fragments",
                "H 0 0 0",
                "H 0 0 2",
                "",
                "#FRAGMENTS",
                "SCHEMA matrix.xyz.fragments.v1",
                "STATUS BUILT",
                "STRATEGY CONNECTED_COMPONENTS",
                "REFERENCE_FRAGMENT F001",
                "[FRAGMENTS]",
                "F001 LABEL=one SIZE=1 ATOMS=1 CHARGE=0 MULTIPLICITY=2",
                "F002 LABEL=two SIZE=1 ATOMS=2 CHARGE=0 MULTIPLICITY=2",
                "[CENTERS]",
                "F001 X=0 Y=0 Z=0",
                "F002 X=0 Y=0 Z=2",
                "[FRAMES]",
                "F001 X=1,0,0 Y=0,1,0 Z=0,0,1",
                "F002 X=1,0,0 Y=0,1,0 Z=0,0,1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    full = CartesianEvaluation(10.0, np.zeros(6), np.eye(6))
    low = CartesianEvaluation(1.0, np.zeros(3), np.eye(3))
    high = CartesianEvaluation(2.0, np.ones(3), 2.0 * np.eye(3))

    result = assemble_fragment_oniom_from_xyzin(
        xyzin,
        full,
        high_by_fragment={"F001": high, "F002": high},
        low_by_fragment={"F001": low, "F002": low},
    )

    assert result.energy_hartree == pytest.approx(12.0)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, np.ones(6))
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2, 2.0 * np.eye(6))


def test_symmetric_two_job_geometry_keeps_high_level_shapes_and_midpoint_centers():
    reference = np.array(
        [
            [-2.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-2.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    first = reference.copy()
    first[1] = [-0.8, 0.0, 0.0]
    first[:3] += [0.0, 0.2, 0.1]
    first[3:] += [0.2, 0.0, 0.0]
    second = reference.copy()
    second[4] = [3.3, 0.0, 0.0]
    second[:3] += [-0.1, 0.0, 0.0]
    second[3:] += [0.0, -0.2, 0.1]

    seed = symmetric_two_oniom_geometry_seed(
        reference,
        first,
        second,
        fragment_one_atoms=(0, 1, 2),
        fragment_two_atoms=(3, 4, 5),
    )

    from matrix_chem import kabsch_align

    aligned_first = kabsch_align(first, reference)
    aligned_second = kabsch_align(second, reference)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert np.linalg.norm(seed[i] - seed[j]) == pytest.approx(
            np.linalg.norm(aligned_first[i] - aligned_first[j])
        )
    for i, j in ((3, 4), (3, 5), (4, 5)):
        assert np.linalg.norm(seed[i] - seed[j]) == pytest.approx(
            np.linalg.norm(aligned_second[i] - aligned_second[j])
        )
    np.testing.assert_allclose(
        np.mean(seed[:3], axis=0),
        0.5 * (np.mean(aligned_first[:3], axis=0) + np.mean(aligned_second[:3], axis=0)),
    )
    np.testing.assert_allclose(
        np.mean(seed[3:], axis=0),
        0.5 * (np.mean(aligned_first[3:], axis=0) + np.mean(aligned_second[3:], axis=0)),
    )


def test_cartesian_hessian_is_rotated_covariantly_to_reference():
    moving = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    reference = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    hessian = np.zeros((6, 6))
    hessian[0, 0] = 2.0
    hessian[3, 3] = 3.0

    rotated = align_cartesian_hessian_to_reference(hessian, moving, reference)

    assert rotated[1, 1] == pytest.approx(2.0)
    assert rotated[4, 4] == pytest.approx(3.0)
    assert np.linalg.norm(rotated - rotated.T) < 1.0e-14


def test_fragment_optimizer_blocks_replace_only_intramolecular_submatrices():
    base = np.arange(16, dtype=float).reshape(4, 4)
    base = base + base.T
    result = assemble_fragment_optimizer_hessian_blocks(
        base,
        ("f1a", "inter1", "f2a", "inter2"),
        ((("f1a",), np.array([[101.0]])), (("f2a",), np.array([[202.0]]))),
    )

    assert result[0, 0] == pytest.approx(101.0)
    assert result[2, 2] == pytest.approx(202.0)
    assert result[0, 1] == pytest.approx(base[0, 1])
    assert result[1, 3] == pytest.approx(base[1, 3])
