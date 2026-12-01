from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    MolecularSymmetry,
    SymmetryOperation,
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    write_validation_section,
)
from matrix_link import TypedOnicRuntime
from matrix_smith import (
    FrozenGIC,
    GICDefinition,
    GICPointGroupOperation,
    GICPrimitive,
    build_audited_composite_onic_definition,
    build_exponential_map_relative_pose_block,
    build_natural_internal_block,
    build_pseudobond_contact_block,
    gaussian_gic_lines_from_xyzin,
    evaluate_exponential_map_relative_pose_block,
    evaluate_natural_internal_block,
    evaluate_pseudobond_contact_block,
    symmetrize_gic_definition,
    write_gicforge_build_sections,
    write_typed_onic_artifact,
)


def _c1_symmetry(natoms: int) -> MolecularSymmetry:
    operation = SymmetryOperation(
        label="E",
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        permutation=tuple(range(1, natoms + 1)),
        max_deviation=0.0,
    )
    return MolecularSymmetry("C1", (operation,), (), 0.0, 0.0)


def _definition(
    coordinates: np.ndarray,
    primitives: tuple[GICPrimitive, ...],
    *,
    backend: str,
) -> GICDefinition:
    return GICDefinition(
        backend=backend,
        point_group="C1",
        symmetrize=True,
        target_rank=len(primitives),
        rank=len(primitives),
        candidate_count=len(primitives),
        reference_coordinates_angstrom=tuple(
            tuple(float(value) for value in row) for row in coordinates
        ),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{index:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="A",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for index, primitive in enumerate(primitives, start=1)
        ),
    )


def _water_definition(coordinates: np.ndarray, *, label: str) -> GICDefinition:
    primitives = (
        GICPrimitive(f"{label}P1", f"{label}OH1", "STRETCH", "R", (1, 2)),
        GICPrimitive(f"{label}P2", f"{label}OH2", "STRETCH", "R", (1, 3)),
        GICPrimitive(f"{label}P3", f"{label}HOH", "BEND", "A", (2, 1, 3)),
    )
    return _definition(coordinates, primitives, backend="finite-ice-natural-sonic.v1")


def _nh3_definition(coordinates: np.ndarray, *, label: str = "N") -> GICDefinition:
    primitives = tuple(
        GICPrimitive(
            f"{label}P{index}",
            f"{label}NH{index}",
            "STRETCH",
            "R",
            (1, hydrogen),
        )
        for index, hydrogen in enumerate((2, 3, 4), start=1)
    ) + tuple(
        GICPrimitive(
            f"{label}P{index}",
            f"{label}HNH{index - 3}",
            "BEND",
            "A",
            atoms,
        )
        for index, atoms in enumerate(((2, 1, 3), (3, 1, 4), (4, 1, 2)), start=4)
    )
    return _definition(coordinates, primitives, backend="nh3-natural-sonic.v1")


def _pose_definition(
    coordinates: np.ndarray,
    reference_atoms: tuple[int, ...],
    moving_atoms: tuple[int, ...],
    *,
    label: str,
) -> GICDefinition:
    primitives = tuple(
        GICPrimitive(
            identifier=f"{label}P{index + 1}",
            name=f"{label}{'T' if index < 3 else 'R'}{index % 3 + 1}",
            family="FRAG_TRANSLATION" if index < 3 else "FRAG_ORIENTATION",
            function="FTRANS" if index < 3 else "FROT",
            atoms=moving_atoms,
            mode=index % 3,
            ref_atoms=reference_atoms,
            refs=(f"{label}.MOV", f"{label}.REF"),
            frame_atoms=(moving_atoms[1], moving_atoms[2]) if index >= 3 else (),
            ref_frame_atoms=(reference_atoms[1], reference_atoms[2]),
        )
        for index in range(6)
    )
    return _definition(coordinates, primitives, backend="typed-relative-pose.v1")


def _contact_definition(
    coordinates: np.ndarray,
    *,
    label: str,
) -> GICDefinition:
    pairs = ((1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (1, 6))
    primitives = tuple(
        GICPrimitive(
            identifier=f"{label}P{index}",
            name=f"{label}PB{index}",
            family="PSEUDO_BOND_DISTANCE",
            function="R",
            atoms=pair,
        )
        for index, pair in enumerate(pairs, start=1)
    )
    return _definition(coordinates, primitives, backend="typed-pseudobond-contact.v1")


def _composite(
    atoms: tuple[str, ...],
    coordinates: np.ndarray,
    blocks,
    matrices,
    *,
    provenance: str,
):
    return build_audited_composite_onic_definition(
        atoms,
        coordinates,
        blocks=blocks,
        block_b_matrices=matrices,
        symmetry=_c1_symmetry(len(atoms)),
        orientation="SONIC",
        provenance=(provenance,),
    )


def _adapt_definition_to_c1_site(
    definition: GICDefinition,
    atom_symbols: tuple[str, ...],
) -> GICDefinition:
    operation = GICPointGroupOperation(
        label="E",
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        permutation=tuple(range(1, len(atom_symbols) + 1)),
    )
    return symmetrize_gic_definition(
        replace(definition, point_group="C1"),
        atom_symbols=atom_symbols,
        symmetry_operations=(operation,),
    )


@pytest.fixture(scope="module")
def finite_ice_contracts():
    waters = (
        np.asarray(((0.00, 0.00, 0.00), (0.96, 0.00, 0.00), (-0.24, 0.93, 0.00))),
        np.asarray(((2.72, 0.18, 0.28), (3.10, 1.02, 0.05), (3.33, -0.52, 0.46))),
        np.asarray(((1.20, 2.58, -0.22), (0.55, 3.24, -0.45), (2.02, 3.03, -0.05))),
    )
    nh3 = np.asarray(
        ((1.35, 1.20, 2.75), (2.23, 1.20, 3.12), (0.91, 1.96, 3.12), (0.91, 0.44, 3.12))
    )
    coordinates = np.vstack((*waters, nh3))
    atoms = ("O", "H", "H") * 3 + ("N", "H", "H", "H")
    owned_blocks = []
    payloads: dict[str, GICDefinition] = {}
    matrices = []
    for index, water in enumerate(waters, start=1):
        definition = _water_definition(water, label=f"W{index}")
        atoms_one = tuple(range(3 * index - 2, 3 * index + 1))
        block = build_natural_internal_block(
            definition,
            atom_indices_one_based=atoms_one,
            block_identifier=f"W{index}",
            block_kind="SUBSTRATE",
        )
        owned_blocks.append(block)
        payloads[block.identifier] = definition
        matrices.append(evaluate_natural_internal_block(block, definition, coordinates).b_matrix)
    nh3_definition = _nh3_definition(nh3)
    molecule = build_natural_internal_block(
        nh3_definition,
        atom_indices_one_based=(10, 11, 12, 13),
        block_identifier="NH3",
    )
    owned_blocks.append(molecule)
    payloads[molecule.identifier] = nh3_definition
    matrices.append(evaluate_natural_internal_block(molecule, nh3_definition, coordinates).b_matrix)

    network_poses = []
    network_matrices = []
    for identifier, left, right in (("ICE12", 0, 1), ("ICE23", 1, 2)):
        definition = _pose_definition(
            coordinates,
            owned_blocks[left].atom_indices_one_based,
            owned_blocks[right].atom_indices_one_based,
            label=identifier,
        )
        pose = build_exponential_map_relative_pose_block(
            definition,
            reference_block=owned_blocks[left],
            moving_block=owned_blocks[right],
            block_identifier=identifier,
        )
        network_poses.append(pose)
        payloads[identifier] = definition
        network_matrices.append(
            evaluate_exponential_map_relative_pose_block(
                pose,
                definition,
                coordinates,
                reference_block=owned_blocks[left],
                moving_block=owned_blocks[right],
            ).b_matrix
        )

    adsorption_pose_definition = _pose_definition(
        coordinates,
        owned_blocks[1].atom_indices_one_based,
        molecule.atom_indices_one_based,
        label="ADS_EXP",
    )
    adsorption_pose = build_exponential_map_relative_pose_block(
        adsorption_pose_definition,
        reference_block=owned_blocks[1],
        moving_block=molecule,
        block_identifier="ADS_EXP",
    )
    adsorption_pose_b = evaluate_exponential_map_relative_pose_block(
        adsorption_pose,
        adsorption_pose_definition,
        coordinates,
        reference_block=owned_blocks[1],
        moving_block=molecule,
    ).b_matrix

    contact_coordinates = coordinates[[3, 4, 5, 9, 10, 11, 12]]
    contact_definition = _contact_definition(contact_coordinates, label="ADS_PB")
    adsorption_contact = build_pseudobond_contact_block(
        contact_definition,
        reference_block=owned_blocks[1],
        moving_block=molecule,
        block_identifier="ADS_PB",
    )
    adsorption_contact_b = evaluate_pseudobond_contact_block(
        adsorption_contact,
        contact_definition,
        coordinates,
        reference_block=owned_blocks[1],
        moving_block=molecule,
    ).b_matrix

    common_blocks = (*owned_blocks, *network_poses)
    common_matrices = (*matrices, *network_matrices)
    exp_payloads = {**payloads, "ADS_EXP": adsorption_pose_definition}
    contact_payloads = {**payloads, "ADS_PB": contact_definition}
    return (
        atoms,
        coordinates,
        (
            _composite(
                atoms,
                coordinates,
                (*common_blocks, adsorption_pose),
                (*common_matrices, adsorption_pose_b),
                provenance="FINITE_ICE_NH3_EXPONENTIAL_MAP_FIXTURE",
            ),
            exp_payloads,
        ),
        (
            _composite(
                atoms,
                coordinates,
                (*common_blocks, adsorption_contact),
                (*common_matrices, adsorption_contact_b),
                provenance="FINITE_ICE_NH3_PSEUDOBOND_FIXTURE",
            ),
            contact_payloads,
        ),
    )


def test_nh3_on_finite_ice_network_supports_contact_and_continuous_pose(
    finite_ice_contracts,
    tmp_path: Path,
) -> None:
    atoms, coordinates, *variants = finite_ice_contracts
    for index, (definition, payloads) in enumerate(variants, start=1):
        assert definition.global_audit.target_rank == 3 * len(atoms) - 6
        assert definition.global_audit.status == "PASS"
        target = tmp_path / f"ice-nh3-{index}.xyzin"
        target.write_text(
            f"{len(atoms)}\nfinite ice--NH3 typed ONIC fixture\n"
            + "".join(
                f"{atom} {x:.12f} {y:.12f} {z:.12f}\n"
                for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
            ),
            encoding="utf-8",
        )
        write_typed_onic_artifact(target, definition, payloads=payloads)
        runtime = TypedOnicRuntime.from_xyzin(target)
        assert runtime.evaluate(coordinates).b_matrix.row_count == definition.global_audit.target_rank
        gaussian_lines = gaussian_gic_lines_from_xyzin(target)
        final_labels = {
            line.split("=", 1)[0].split("(", 1)[0].strip()
            for line in gaussian_lines
            if "=" in line
            and "(Inactive)" not in line
            and line.split("=", 1)[0].split("(", 1)[0].strip()[:1] in "CINEP"
        }
        assert len(final_labels) == definition.global_audit.target_rank
        assert all("." not in label for label in final_labels)
    assert variants[0][0].blocks[-1].representation == "EXPONENTIAL_MAP"
    assert variants[1][0].blocks[-1].representation == "PSEUDO_BOND_CONTACT"


def _nh3_above(substrate: np.ndarray, *, offset: float = 2.8) -> np.ndarray:
    center = np.mean(substrate, axis=0)
    nitrogen = center + np.asarray((0.0, 0.0, float(np.max(substrate[:, 2]) - center[2]) + offset))
    return np.asarray(
        (
            nitrogen,
            nitrogen + (0.88, 0.00, 0.37),
            nitrogen + (-0.44, 0.76, 0.37),
            nitrogen + (-0.44, -0.76, 0.37),
        )
    )


def _standard_sonic_substrate_composite(
    substrate_atoms: tuple[str, ...],
    substrate_coordinates: np.ndarray,
    substrate_definition: GICDefinition,
    *,
    provenance: str,
    local_symmetry_provenance: str,
):
    nh3 = _nh3_above(substrate_coordinates)
    coordinates = np.vstack((substrate_coordinates, nh3))
    atoms = (*substrate_atoms, "N", "H", "H", "H")
    substrate = build_natural_internal_block(
        substrate_definition,
        atom_indices_one_based=tuple(range(1, len(substrate_atoms) + 1)),
        block_identifier="SUB1",
        block_kind="SUBSTRATE",
        local_symmetry_provenance=local_symmetry_provenance,
    )
    nh3_definition = _nh3_definition(nh3)
    molecule_atoms = tuple(range(len(substrate_atoms) + 1, len(atoms) + 1))
    molecule = build_natural_internal_block(
        nh3_definition,
        atom_indices_one_based=molecule_atoms,
        block_identifier="NH3",
    )
    pose_definition = _pose_definition(
        coordinates,
        substrate.atom_indices_one_based,
        molecule.atom_indices_one_based,
        label="POSE1",
    )
    pose = build_exponential_map_relative_pose_block(
        pose_definition,
        reference_block=substrate,
        moving_block=molecule,
    )
    substrate_b = evaluate_natural_internal_block(
        substrate,
        substrate_definition,
        coordinates,
    ).b_matrix
    molecule_b = evaluate_natural_internal_block(
        molecule,
        nh3_definition,
        coordinates,
    ).b_matrix
    pose_b = evaluate_exponential_map_relative_pose_block(
        pose,
        pose_definition,
        coordinates,
        reference_block=substrate,
        moving_block=molecule,
    ).b_matrix
    composite = _composite(
        atoms,
        coordinates,
        (substrate, molecule, pose),
        (substrate_b, molecule_b, pose_b),
        provenance=provenance,
    )
    return atoms, coordinates, composite, {
        "SUB1": substrate_definition,
        "NH3": nh3_definition,
        "POSE1": pose_definition,
    }


def test_nh3_on_finite_graphene_uses_domain_first_sonic(tmp_path: Path) -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "data/lcb26/l1_geometries/records/00257_pyrene_8f05c3b301.xyz"
    )
    xyzin = tmp_path / "pyrene.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    local_definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
        local_salc=False,
    )
    geometry = read_enriched_xyz(xyzin)
    definition = _adapt_definition_to_c1_site(local_definition, geometry.atoms)
    atoms, coordinates, composite, payloads = _standard_sonic_substrate_composite(
        geometry.atoms,
        geometry.coordinates_angstrom,
        definition,
        provenance="FINITE_GRAPHENE_NH3_DOMAIN_FIRST_FIXTURE",
        local_symmetry_provenance=(
            f"STANDARD_DOMAIN_FIRST_SONIC;PRISTINE_LOCAL_POINT_GROUP="
            f"{local_definition.point_group};FINAL_SITE_SUBGROUP=C1"
        ),
    )

    assert composite.blocks[0].representation == "NATURAL_INTERNAL"
    assert "STANDARD_DOMAIN_FIRST_SONIC" in composite.blocks[0].local_symmetry_provenance
    assert composite.global_audit.target_rank == 3 * len(atoms) - 6
    runtime = TypedOnicRuntime(composite, payloads=payloads)
    assert runtime.evaluate(coordinates).b_matrix.row_count == composite.global_audit.target_rank


def _ideal_c60_coordinates(edge_length_angstrom: float = 1.40) -> np.ndarray:
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    icosahedron = []
    for first, second in itertools.product((-1.0, 1.0), repeat=2):
        icosahedron.extend(
            ((0.0, first, second * phi), (first, second * phi, 0.0), (first * phi, 0.0, second))
        )
    vertices = np.unique(np.asarray(icosahedron), axis=0)
    distances = np.linalg.norm(vertices[:, None] - vertices[None, :], axis=2)
    edges = tuple(
        (left, right)
        for left in range(12)
        for right in range(left + 1, 12)
        if abs(float(distances[left, right]) - 2.0) < 1.0e-10
    )
    return np.asarray(
        [
            point
            for left, right in edges
            for point in (
                (2.0 * vertices[left] + vertices[right]) / 3.0,
                (2.0 * vertices[right] + vertices[left]) / 3.0,
            )
        ]
    ) * (edge_length_angstrom / (2.0 / 3.0))


def test_nh3_c60_nonbonded_direct_sum_has_rank_186(tmp_path: Path) -> None:
    c60 = _ideal_c60_coordinates()
    xyz = tmp_path / "c60.xyz"
    xyzin = tmp_path / "c60.xyzin"
    xyz.write_text(
        "60\nideal Ih C60 typed ONIC fixture\n"
        + "".join(f"C {x:.12f} {y:.12f} {z:.12f}\n" for x, y, z in c60),
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    local_definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
        local_salc=False,
    )
    geometry = read_enriched_xyz(xyzin)
    definition = _adapt_definition_to_c1_site(local_definition, geometry.atoms)
    atoms, coordinates, composite, payloads = _standard_sonic_substrate_composite(
        geometry.atoms,
        geometry.coordinates_angstrom,
        definition,
        provenance="C60_NH3_NONBONDED_LOCAL_IH_FIXTURE",
        local_symmetry_provenance=(
            f"STANDARD_DOMAIN_FIRST_SONIC;PRISTINE_LOCAL_POINT_GROUP="
            f"{local_definition.point_group};FINAL_SITE_SUBGROUP=C1"
        ),
    )

    assert local_definition.point_group == "Ih"
    assert composite.blocks[0].exact_retained_group == "C1"
    assert "PRISTINE_LOCAL_POINT_GROUP=Ih" in composite.blocks[0].local_symmetry_provenance
    assert tuple(block.target_rank for block in composite.blocks) == (174, 6, 6)
    assert composite.global_audit.target_rank == 186 == 3 * len(atoms) - 6
    runtime = TypedOnicRuntime(composite, payloads=payloads)
    evaluation = runtime.evaluate(coordinates)
    assert evaluation.b_matrix.row_count == 186
    assert np.linalg.matrix_rank(evaluation.b_matrix.to_dense(), tol=1.0e-9) == 186
