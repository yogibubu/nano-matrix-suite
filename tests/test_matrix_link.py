from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_link import (
    extract_legacy_smiles_input,
    smiles_to_geometry,
)
from matrix_chem import (
    MATRIX_XYZ_SYNTHONS_SCHEMA,
    MATRIX_XYZ_TOPOLOGY_SCHEMA,
    MolecularGeometry,
    analyze_molecular_quasisymmetry,
    atomic_mass,
    complete_valence_hydrogens,
    orient_molecular_geometry_to_principal_axes,
    pauling_bond_order,
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    read_geometry,
    read_molecular_symmetry,
    read_symmetry_thresholds,
)
from matrix_core import read_sectioned_lines, section_content
from matrix_chem.symmetry import (
    MolecularSymmetry,
    SymmetryOperation,
    analyze_molecular_symmetry,
    candidate_ops,
    group_label,
    symmetrize_molecular_geometry,
)
from matrix_chem.topology.elements import atomic_number
from matrix_switch import STRICT_SWITCH


CORPUS = Path(__file__).resolve().parent / "fixtures" / "test_molecules" / "molecules"


def test_oracle_hydrogen_completion_is_deterministic_and_valence_closed():
    heavy = MolecularGeometry(
        atoms=("C",),
        coordinates_angstrom=np.zeros((1, 3)),
        comment="methane heavy-atom seed",
    )
    first = complete_valence_hydrogens(heavy, ())
    second = complete_valence_hydrogens(heavy, ())

    assert first.geometry.atoms == ("C", "H", "H", "H", "H")
    assert first.bonds == ((0, 1), (0, 2), (0, 3), (0, 4))
    np.testing.assert_allclose(
        first.geometry.coordinates_angstrom,
        second.geometry.coordinates_angstrom,
        atol=0.0,
    )
    distances = np.linalg.norm(first.geometry.coordinates_angstrom[1:], axis=1)
    np.testing.assert_allclose(distances, np.full(4, 1.09), atol=1.0e-12)


def test_group_label_distinguishes_principal_c2_from_perpendicular_c2_axes():
    identity = ("E", np.eye(3), 0.0)
    c2x = ("C2x^1", np.diag((1.0, -1.0, -1.0)), 0.0)
    c2y = ("C2y^1", np.diag((-1.0, 1.0, -1.0)), 0.0)
    c2z = ("C2z^1", np.diag((-1.0, -1.0, 1.0)), 0.0)

    assert group_label((identity, c2y)) == "C2"
    assert group_label((identity, c2x, c2y, c2z)) == "D2"


@pytest.mark.parametrize(
    ("label", "operation", "expected"),
    (
        (
            "C2_arbitrary",
            np.asarray(
                (
                    (-0.5, np.sqrt(3.0) / 2.0, 0.0),
                    (np.sqrt(3.0) / 2.0, 0.5, 0.0),
                    (0.0, 0.0, -1.0),
                )
            ),
            "C2",
        ),
        (
            "sigma_arbitrary",
            np.eye(3)
            - 2.0 * np.outer((1.0, 2.0, 3.0), (1.0, 2.0, 3.0)) / 14.0,
            "Cs",
        ),
        ("inversion", -np.eye(3), "Ci"),
    ),
)
def test_group_label_classifies_order_two_groups_independently_of_frame(
    label,
    operation,
    expected,
):
    identity = ("E", np.eye(3), 0.0)
    assert group_label((identity, (label, operation, 0.0))) == expected


def test_spherical_top_principal_orientation_is_rigid_covariant():
    coordinates = np.asarray(
        (
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
            (-1.0, 1.0, -1.0),
            (1.0, 1.0, -1.0),
            (1.0, -1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, -1.0, -1.0),
            (-1.0, -1.0, 1.0),
        )
    )
    geometry = MolecularGeometry(atoms=("C",) * 8, coordinates_angstrom=coordinates)
    angle = 0.731
    axis = np.asarray((1.0, 2.0, -0.5), dtype=float)
    axis /= np.linalg.norm(axis)
    cross = np.asarray(
        ((0.0, -axis[2], axis[1]), (axis[2], 0.0, -axis[0]), (-axis[1], axis[0], 0.0))
    )
    rotation = (
        np.eye(3) * np.cos(angle)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * cross
    )
    transformed = MolecularGeometry(
        atoms=geometry.atoms,
        coordinates_angstrom=coordinates @ rotation.T + np.asarray((2.3, -1.7, 0.4)),
    )

    reference = orient_molecular_geometry_to_principal_axes(geometry)
    rotated = orient_molecular_geometry_to_principal_axes(transformed)

    np.testing.assert_allclose(
        rotated.coordinates_angstrom,
        reference.coordinates_angstrom,
        atol=2.0e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        reference.coordinates_angstrom[0],
        np.asarray((1.0, 0.0, -np.sqrt(2.0))),
        atol=2.0e-12,
        rtol=0.0,
    )
    reference_symmetry = analyze_molecular_symmetry(
        reference,
        distance_tolerance=1.0e-8,
        inertia_tolerance=1.0e-8,
        max_rotation_order=6,
    )
    rotated_symmetry = analyze_molecular_symmetry(
        rotated,
        distance_tolerance=1.0e-8,
        inertia_tolerance=1.0e-8,
        max_rotation_order=6,
    )
    assert reference_symmetry.point_group == rotated_symmetry.point_group == "Oh"
    assert tuple(operation.label for operation in reference_symmetry.operations) == tuple(
        operation.label for operation in rotated_symmetry.operations
    )
    assert tuple(operation.permutation for operation in reference_symmetry.operations) == tuple(
        operation.permutation for operation in rotated_symmetry.operations
    )
    np.testing.assert_allclose(
        np.asarray([operation.rotation for operation in reference_symmetry.operations]),
        np.asarray([operation.rotation for operation in rotated_symmetry.operations]),
        atol=2.0e-12,
        rtol=0.0,
    )


def test_cartesian_symmetry_projection_requires_complete_group():
    geometry = MolecularGeometry(
        atoms=("C", "H"),
        coordinates_angstrom=np.asarray(((0.0, 0.0, 0.0), (1.0, 0.2, 0.0))),
        comment="incomplete D2 operation probe",
        source_format="xyz",
        source_path=None,
    )
    identity = SymmetryOperation(
        label="E",
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        permutation=(1, 2),
        max_deviation=0.0,
    )
    c2 = SymmetryOperation(
        label="C2z^1",
        rotation=((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        permutation=(1, 2),
        max_deviation=0.2,
    )
    incomplete = MolecularSymmetry(
        point_group="D2",
        operations=(identity, c2),
        atom_classes=((1,), (2,)),
        max_deviation=0.2,
        mean_deviation=0.1,
    )

    projected = symmetrize_molecular_geometry(geometry, incomplete)

    assert np.array_equal(projected.coordinates_angstrom, geometry.coordinates_angstrom)


def test_link_preprocess_writes_avogadro_compatible_enriched_xyz(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.0 0.0 0.0",
                "H 0.0 0.0 1.0",
                "H 0.0 1.0 0.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "oracle.xyz"

    result = preprocess_to_enriched_xyz(source, target)
    lines = read_sectioned_lines(target)

    assert result.path == target
    assert lines[:2] == ["3", "water"]
    assert section_content(lines, "SOURCE")[0] == "SCHEMA oracle.xyz.source.v1"
    symmetry = section_content(lines, "SYMMETRY")
    assert "POINT_GROUP C2v" in symmetry
    assert "OPERATION_COUNT 4" in symmetry
    assert "[OPERATIONS]" in symmetry
    assert any("LABEL=sigma_yz" in line for line in symmetry)
    assert section_content(lines, "TOPOLOGY")[0] == f"SCHEMA {MATRIX_XYZ_TOPOLOGY_SCHEMA}"
    aromaticity = section_content(lines, "AROMATICITY")
    assert aromaticity[0] == "SCHEMA matrix.xyz.aromaticity.v1"
    assert "MODEL GEOMETRY_FIRST_HUCKEL_FUSED_V2" in aromaticity
    assert "PLANARITY_PROJECTOR LOCAL_RING_PLANES_SHARED_ATOM_AVERAGE" in aromaticity
    synthon_section = section_content(lines, "SYNTHONS")
    assert synthon_section[0] == f"SCHEMA {MATRIX_XYZ_SYNTHONS_SCHEMA}"
    assert (
        "COLUMNS ATOM Z ZEFF CHARGE COVALENCY DELOCALIZATION RADIAL_DISPERSION "
        "STRAIN SIGMA_INDEX PI_INDEX PI_PI_INDEX SIGNATURE"
        in synthon_section
    )
    synthon_rows = [
        fields for line in synthon_section if (fields := line.split()) and fields[0].isdigit()
    ]
    assert synthon_rows
    assert all(len(row) == 12 for row in synthon_rows)
    assert result.topology_bond_count == 2

    thresholds = read_symmetry_thresholds(target)
    assert thresholds.distance_angstrom == pytest.approx(1.0e-3)
    assert thresholds.inertia_relative == pytest.approx(1.0e-3)
    assert thresholds.max_rotation_order == 6
    frozen_symmetry = read_molecular_symmetry(target)
    assert frozen_symmetry.point_group == "C2v"
    assert len(frozen_symmetry.operations) == 4
    assert frozen_symmetry.atom_classes == ((1,), (2, 3))

    geometry = read_enriched_xyz(target)
    assert geometry.atoms == ("O", "H", "H")
    masses = np.asarray([atomic_mass(atomic_number(atom)) for atom in geometry.atoms])
    center = np.average(geometry.coordinates_angstrom, axis=0, weights=masses)
    np.testing.assert_allclose(center, np.zeros(3), atol=1.0e-8)
    centered = geometry.coordinates_angstrom - center
    inertia = sum(
        mass * (np.dot(vector, vector) * np.eye(3) - np.outer(vector, vector))
        for mass, vector in zip(masses, centered, strict=True)
    )
    np.testing.assert_allclose(inertia - np.diag(np.diag(inertia)), np.zeros((3, 3)), atol=1.0e-7)
    assert set(geometry.metadata["sections"]) >= {"SOURCE", "SYMMETRY", "TOPOLOGY", "SYNTHONS"}


def test_preprocess_projects_assigned_symmetry_before_coordinate_construction(tmp_path):
    source = tmp_path / "formaldehyde.xyz"
    source.write_text(
        "\n".join(
            [
                "4",
                "slightly distorted planar formaldehyde",
                "C  0.0000  0.0000  0.0000",
                "O  1.2100  0.0000  0.0004",
                "H -0.5900  0.9300 -0.0003",
                "H -0.5900 -0.9300  0.0002",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "formaldehyde.xyzin"
    result = preprocess_to_enriched_xyz(source, target)
    geometry = read_enriched_xyz(target)

    assert result.point_group != "C1"
    assert f"POINT_GROUP {result.point_group}" in section_content(
        read_sectioned_lines(target), "SYMMETRY"
    )
    symmetry_section = section_content(read_sectioned_lines(target), "SYMMETRY")
    assert "CARTESIAN_PROJECTION_STATUS APPLIED" in symmetry_section
    assert any(
        line.startswith("CARTESIAN_PROJECTION_MAX_DISPLACEMENT_ANGSTROM ")
        for line in symmetry_section
    )
    assert any(
        line.startswith("CARTESIAN_PROJECTION_RMS_DISPLACEMENT_ANGSTROM ")
        for line in symmetry_section
    )
    exact = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-7,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )
    assert exact.point_group == result.point_group
    assert exact.max_deviation < 1.0e-7


def test_general_cartesian_canonicalization_handles_symmetric_top(tmp_path):
    source = tmp_path / "distorted_d3d.xyz"
    source.write_text(
        "\n".join(
            (
                "6",
                "slightly distorted D3d carbon chair",
                "C  0.00000349  1.45193272 -0.25669324",
                "C  1.25741261  0.72596328  0.25669222",
                "C  1.25740871 -0.72596957 -0.25669353",
                "C -0.00000349 -1.45193272  0.25669324",
                "C -1.25741261 -0.72596328 -0.25669222",
                "C -1.25740871  0.72596957  0.25669353",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "canonical_d3d.xyzin"

    result = preprocess_to_enriched_xyz(source, target)
    geometry = read_enriched_xyz(target)
    coordinates = geometry.coordinates_angstrom

    assert result.point_group == "D3d"
    assert coordinates[0, 0] == 0.0
    assert coordinates[3, 0] == 0.0
    assert coordinates[1, 0] == coordinates[2, 0]
    assert coordinates[1, 1] == -coordinates[2, 1]
    assert coordinates[1, 2] == -coordinates[2, 2]
    assert coordinates[0, 1] == -coordinates[3, 1]
    assert coordinates[0, 2] == -coordinates[3, 2]


def test_absolute_symmetry_threshold_selects_and_exactly_projects_quasisymmetric_group():
    geometry = MolecularGeometry(
        atoms=("C", "O", "H", "H"),
        coordinates_angstrom=np.asarray(
            (
                (0.0000, 0.0000, 0.0000),
                (1.2100, 0.0000, 0.0004),
                (-0.5900, 0.9300, -0.0003),
                (-0.5900, -0.9300, 0.0002),
            )
        ),
        comment="quasi-C2v formaldehyde",
    )

    strict = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-4,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )
    selected = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=2.0e-4,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )

    assert strict.point_group == "Cs"
    assert selected.point_group == "C2v"
    assert 1.0e-4 < selected.max_deviation < 2.0e-4

    projected = symmetrize_molecular_geometry(geometry, selected)
    displacement = np.linalg.norm(
        projected.coordinates_angstrom - geometry.coordinates_angstrom,
        axis=1,
    )
    assert 0.0 < float(np.max(displacement)) < 2.0e-4
    assert projected.metadata["cartesian_symmetrized_point_group"] == "C2v"

    exact = analyze_molecular_symmetry(
        projected,
        distance_tolerance=1.0e-8,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )
    assert exact.point_group == "C2v"
    assert exact.max_deviation < 1.0e-12


def test_quasisymmetry_promotion_requires_a_topology_automorphism():
    geometry = MolecularGeometry(
        atoms=("C", "O", "H", "H"),
        coordinates_angstrom=np.asarray(
            (
                (0.0000, 0.0000, 0.0000),
                (1.2100, 0.0000, 0.0004),
                (-0.5900, 0.9300, -0.0003),
                (-0.5900, -0.9300, 0.0002),
            )
        ),
        comment="quasi-C2v formaldehyde",
    )

    accepted = analyze_molecular_quasisymmetry(
        geometry,
        distance_tolerance=1.0e-4,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
        topology_bonds=((0, 1), (0, 2), (0, 3)),
        topology_edge_labels={
            (0, 1): "DOUBLE",
            (0, 2): "SINGLE",
            (0, 3): "SINGLE",
        },
    )
    rejected = analyze_molecular_quasisymmetry(
        geometry,
        distance_tolerance=1.0e-4,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
        topology_bonds=((0, 1), (0, 2), (1, 3)),
    )
    edge_rejected = analyze_molecular_quasisymmetry(
        geometry,
        distance_tolerance=1.0e-4,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
        topology_bonds=((0, 1), (0, 2), (0, 3)),
        topology_edge_labels={
            (0, 1): "DOUBLE",
            (0, 2): "SINGLE",
            (0, 3): "DOUBLE",
        },
    )

    assert accepted.strict_symmetry.point_group == "Cs"
    assert accepted.proposed_symmetry.point_group == "C2v"
    assert accepted.promoted
    assert accepted.topology_validated
    assert accepted.recognition_tolerance_angstrom < accepted.search_limit_angstrom
    assert rejected.proposed_symmetry.point_group == "Cs"
    assert not rejected.promoted
    assert not rejected.topology_validated
    assert edge_rejected.proposed_symmetry.point_group == "Cs"
    assert not edge_rejected.promoted
    assert not edge_rejected.topology_validated


def test_strict_symmetry_tolerance_can_exceed_relaxed_search_default():
    geometry = MolecularGeometry(
        atoms=("O", "H", "H"),
        coordinates_angstrom=np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.758, 0.0, 0.504),
                (-0.758, 0.0, 0.504),
            )
        ),
        comment="exact water",
    )

    analysis = analyze_molecular_quasisymmetry(
        geometry,
        distance_tolerance=5.0e-2,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
        topology_bonds=((0, 1), (0, 2)),
        maximum_distance_tolerance=3.0e-2,
    )

    assert analysis.search_limit_angstrom == pytest.approx(5.0e-2)
    assert analysis.proposed_symmetry == analysis.strict_symmetry
    assert not analysis.promoted


@pytest.mark.parametrize(
    ("source_name", "expected_group", "minimum_required", "maximum_required"),
    (
        ("oxane.smi", "Cs", 1.0e-2, 3.0e-2),
        ("norbornadiene.inp", "C2v", 3.0e-3, 1.0e-2),
    ),
)
def test_switch_seeds_use_topology_qualified_quasisymmetry_without_hidden_relaxation(
    tmp_path,
    source_name,
    expected_group,
    minimum_required,
    maximum_required,
):
    target = tmp_path / f"{Path(source_name).stem}.xyzin"

    result = preprocess_to_enriched_xyz(CORPUS / source_name, target)
    symmetry = read_molecular_symmetry(target)

    assert result.input_geometry.metadata["relaxation_method"] == "NONE"
    assert result.point_group == expected_group
    assert result.cartesian_symmetry_status == "QUASI_SYMMETRY_PROJECTED"
    required = result.symmetrization_required_threshold_angstrom
    assert required is not None
    assert minimum_required < required < maximum_required
    assert symmetry.point_group == expected_group
    assert symmetry.max_deviation < 1.0e-7


def test_sub_microangstrom_symmetry_noise_does_not_replace_cartesian_reference():
    geometry = MolecularGeometry(
        atoms=("C", "O", "H", "H"),
        coordinates_angstrom=np.asarray(
            (
                (0.0000, 0.0000, 0.0000),
                (1.2100, 0.0000, 0.0004),
                (-0.5900, 0.9300, -0.0003),
                (-0.5900, -0.9300, 0.0002),
            )
        ),
        comment="sub-microangstrom mirror residual",
    )
    symmetry = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-4,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )

    assert symmetry.point_group == "Cs"
    assert 0.0 < symmetry.max_deviation < 5.0e-7
    projected = symmetrize_molecular_geometry(geometry, symmetry)
    assert np.array_equal(projected.coordinates_angstrom, geometry.coordinates_angstrom)

    broken = MolecularGeometry(
        atoms=geometry.atoms,
        coordinates_angstrom=geometry.coordinates_angstrom
        + np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.02),
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
            )
        ),
    )
    forced = symmetrize_molecular_geometry(
        broken,
        symmetry,
        force_projection=True,
    )
    assert not np.array_equal(forced.coordinates_angstrom, broken.coordinates_angstrom)


def test_link_preprocess_imports_gaussian_cm5_and_mayer_topology(tmp_path):
    source = tmp_path / "water.log"
    source.write_text(
        "\n".join(
            [
                " Standard orientation:",
                " ---------------------------------------------------------------------",
                " Center     Atomic      Atomic             Coordinates (Angstroms)",
                " Number     Number       Type             X           Y           Z",
                " ---------------------------------------------------------------------",
                "      1          8           0        0.000000    0.000000    0.000000",
                "      2          1           0        0.000000    0.000000    0.960000",
                "      3          1           0        0.000000    0.760000   -0.580000",
                " ---------------------------------------------------------------------",
                " Hirshfeld charges, spin densities, dipoles, and CM5 charges",
                "   1  O   -0.0100   0.0000  -0.4000",
                "   2  H    0.0100   0.0000   0.2000",
                "   3  H    0.0100   0.0000   0.2000",
                "",
                " Mayer bond orders and valences:",
                "  B( 1-O, 2-H)=0.9000 B( 1-O, 3-H)=0.9100",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "water.xyzin"

    result = preprocess_to_enriched_xyz(source, target)
    lines = read_sectioned_lines(target)
    gaussian = section_content(lines, "GAUSSIAN_TOPOLOGY")
    synthons = section_content(lines, "SYNTHONS")
    topology = section_content(lines, "TOPOLOGY")

    assert result.topology_bond_count == 2
    assert "CM5 1 -0.4000000000" in gaussian
    assert "BO_SOURCE = Mayer" in gaussian
    assert "CHARGE_SOURCE QM CM5" in synthons
    assert "BOND_ORDER_SOURCE QM Mayer" in topology
    assert "[BOND_ORDERS]" in topology
    assert any(line.startswith("1 2 0.9") for line in topology)
    assert any(line.startswith("1 3 0.91") for line in topology)
    oxygen_line = next(line for line in synthons if line.startswith("1 O "))
    assert float(oxygen_line.split()[3]) == -0.4


def test_link_preprocess_does_not_treat_molfile_bond_types_as_a_second_oracle_model(tmp_path):
    source = tmp_path / "ethene.mol"
    source.write_text(
        "\n".join(
            [
                "ethene",
                "MATRIX",
                "",
                "  2  1  0  0  0  0            999 V2000",
                "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
                "    1.3400    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
                "  1  2  2  0  0  0  0",
                "M  END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "ethene.xyzin"

    preprocess_to_enriched_xyz(source, target)
    topology = section_content(read_sectioned_lines(target), "TOPOLOGY")

    assert "BOND_ORDER_SOURCE ORACLE Pauling estimate" in topology
    expected = pauling_bond_order(0, 1, [6, 6], np.asarray(((0, 0, 0), (1.34, 0, 0))))
    observed = float(
        next(line for line in topology if line.startswith("1 2 ") and len(line.split()) == 3)
        .split()[2]
    )
    assert observed == pytest.approx(expected)


def test_link_preprocess_does_not_treat_mol2_bond_types_as_a_second_oracle_model(tmp_path):
    source = tmp_path / "benzene_fragment.mol2"
    source.write_text(
        "\n".join(
            [
                "@<TRIPOS>MOLECULE",
                "benzene_fragment",
                "2 1 0 0 0",
                "SMALL",
                "NO_CHARGES",
                "@<TRIPOS>ATOM",
                "1 C1 0.0 0.0 0.0 C.ar 1 BEN 0.0",
                "2 C2 1.4 0.0 0.0 C.ar 1 BEN 0.0",
                "@<TRIPOS>BOND",
                "1 1 2 ar",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "mol2.xyzin"

    preprocess_to_enriched_xyz(source, target)
    topology = section_content(read_sectioned_lines(target), "TOPOLOGY")

    assert "BOND_ORDER_SOURCE ORACLE Pauling estimate" in topology


def test_link_preprocess_imports_mol2_noncontiguous_atom_ids(tmp_path):
    source = tmp_path / "noncontiguous.mol2"
    source.write_text(
        "\n".join(
            [
                "@<TRIPOS>MOLECULE",
                "noncontiguous",
                "2 1 0 0 0",
                "SMALL",
                "NO_CHARGES",
                "@<TRIPOS>ATOM",
                "10 C10 0.0 0.0 0.0 C.3 1 MOL 0.0",
                "20 O20 1.43 0.0 0.0 O.3 1 MOL 0.0",
                "@<TRIPOS>BOND",
                "1 10 20 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "noncontiguous.xyzin"

    preprocess_to_enriched_xyz(source, target)
    topology = section_content(read_sectioned_lines(target), "TOPOLOGY")

    assert "BOND_ORDER_SOURCE ORACLE Pauling estimate" in topology


def test_link_preprocess_imports_gaussian_fchk_geometry(tmp_path):
    fchk = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "gf" / "h2o.fchk"
    target = tmp_path / "h2o_from_fchk.xyzin"

    result = preprocess_to_enriched_xyz(fchk, target)
    geometry = read_enriched_xyz(target)

    assert result.geometry.source_format == "gaussian_fchk"
    assert geometry.atoms == ("H", "O", "H")
    assert result.topology_bond_count == 2


def test_symmetry_candidate_operations_include_nonprimitive_rotation_powers():
    labels = {label for label, _operation in candidate_ops(max_n=4)}

    assert "C4z^1" in labels
    assert "C4z^2" in labels
    assert "C4z^3" in labels
    assert "sigma_h*C4z^1" in labels


def test_legacy_smiles_input_extraction_reads_title_charge_and_smiles():
    smiles_input = extract_legacy_smiles_input(CORPUS / "pyrrole_smile1.inp")

    assert smiles_input.title == "Pyrrole"
    assert smiles_input.charge == 0
    assert smiles_input.multiplicity == 1
    assert smiles_input.smiles == "[nH]1cccc1"
    assert any("SMILES" in line for line in smiles_input.route_lines)


def test_read_geometry_dispatches_marked_smiles_to_matrix_link(monkeypatch):
    calls = {}

    def fake_smiles_to_geometry(
        smiles,
        *,
        title="",
        charge=None,
        multiplicity=None,
        source_path=None,
        route_lines=(),
        random_seed=0,
        fallback_policy=None,
    ):
        calls["smiles"] = smiles
        calls["title"] = title
        calls["charge"] = charge
        calls["multiplicity"] = multiplicity
        calls["source_path"] = source_path
        calls["route_lines"] = route_lines
        calls["fallback_policy"] = fallback_policy
        return MolecularGeometry(
            atoms=("N", "H"),
            coordinates_angstrom=np.zeros((2, 3)),
            comment=title,
            source_format="smiles_switch",
            source_path=source_path,
            charge=charge,
            multiplicity=multiplicity,
        )

    monkeypatch.setattr("matrix_link.smiles.smiles_to_geometry", fake_smiles_to_geometry)

    geometry = read_geometry(CORPUS / "pyrrole_smile1.inp")

    assert calls["smiles"] == "[nH]1cccc1"
    assert calls["title"] == "Pyrrole"
    assert calls["charge"] == 0
    assert calls["fallback_policy"] is None
    assert geometry.source_format == "smiles_switch"


def test_read_geometry_accepts_xyzin_suffix_as_enriched_xyz(tmp_path):
    source = tmp_path / "optimized.xyzin"
    source.write_text(
        "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.8 0.6\nH 0.0 -0.8 0.6\n"
        "# VALIDATION\nstatus: PASS\n",
        encoding="utf-8",
    )

    geometry = read_geometry(source)

    assert geometry.atoms == ("O", "H", "H")
    assert geometry.source_format == "enriched_xyz"
    assert geometry.metadata["sections"] == ("VALIDATION",)


def test_read_geometry_propagates_strict_switch_policy_for_smiles(tmp_path, monkeypatch):
    source = tmp_path / "ethanol.smi"
    source.write_text("CCO ethanol\n", encoding="utf-8")
    calls = {}

    def fake_smiles_to_geometry(smiles, **kwargs):
        calls["smiles"] = smiles
        calls.update(kwargs)
        return MolecularGeometry(
            atoms=("C", "C", "O"),
            coordinates_angstrom=np.zeros((3, 3)),
            source_format="smiles_switch",
        )

    monkeypatch.setattr("matrix_link.smiles_to_geometry", fake_smiles_to_geometry)

    geometry = read_geometry(source, smiles_fallback_policy=STRICT_SWITCH)

    assert geometry.source_format == "smiles_switch"
    assert calls["smiles"] == "CCO"
    assert calls["fallback_policy"] == STRICT_SWITCH


def test_smiles_to_geometry_uses_internal_switch_seed():
    geometry = smiles_to_geometry("NCC(=O)O", relaxation_method="NONE")

    assert geometry.source_format == "smiles_switch"
    assert geometry.metadata["smiles_parser"] == "MATRIX SWITCH"
    assert geometry.natoms == 10


def test_smiles_to_geometry_default_is_a_side_effect_free_switch_seed(monkeypatch):
    def forbidden_relaxation(*_args, **_kwargs):
        raise AssertionError("geometry parsing must not launch GFN-FF")

    monkeypatch.setattr(
        "matrix_link.smiles._relax_with_gfn_ff",
        forbidden_relaxation,
    )

    geometry = smiles_to_geometry("NCC(=O)O")

    assert geometry.metadata["requested_relaxation"] == "NONE"
    assert geometry.metadata["relaxation_method"] == "NONE"


def test_smiles_to_geometry_rejects_noncanonical_relaxation_selection():
    with pytest.raises(ValueError, match="NONE or GFN_FF"):
        smiles_to_geometry("CCO", relaxation_method="MMFF94_OR_UFF")


def test_smiles_to_geometry_uses_oracle_hydrogen_completion_without_relaxation():
    geometry = smiles_to_geometry("CO", random_seed=1234, relaxation_method="NONE")

    assert geometry.atoms.count("H") == 4
    assert geometry.metadata["hydrogen_completion"] == "MATRIX_VALENCE_COMPLETION"
    assert geometry.metadata["relaxation_method"] == "NONE"
