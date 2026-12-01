from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import numpy as np
import pytest

from matrix_chem import (
    read_oracle_coordinate_atlas_contract,
    preprocess_to_enriched_xyz,
    read_xyz,
    write_validation_section,
)
from matrix_core import read_sectioned_lines, section_content
from matrix_fragments import write_fragment_build_section
from matrix_gaussian import (
    read_gaussian_input,
    validate_gaussian_readallgic_input,
    write_gicforge_gaussian_input,
)
from matrix_oracle import (
    write_oracle_sonic_contract_from_xyzin,
    write_oracle_transition_state_geometry_contract_from_xyzin,
)
from matrix_smith import (
    GICForgeContractError,
    MAX_NORMALIZED_SONIC_CONDITION,
    SOOPMaterializationError,
    build_gic_b_matrix,
    gaussian_gic_lines_from_xyzin,
    write_gicforge_build_sections,
    write_sonic_build_sections_from_cartesian,
)
from matrix_smith.policy import LINEAR_ANGLE_DEGREES


BAKER_TS_GEOMETRIES = (
    Path(__file__).resolve().parents[1] / "benchmarks" / "smith" / "baker_ts" / "geometries"
)
BAKER_TS_RESCUED_SOOP = {"05_cyclopropyl", "07_bicyclobutane"}


def _write_xyz(path: Path, atoms: tuple[str, ...], coordinates: np.ndarray) -> Path:
    lines = [str(len(atoms)), "pysisyphus Baker-TS standard geometry"]
    lines.extend(
        f"{atom:2s} {x: .9f} {y: .9f} {z: .9f}"
        for atom, (x, y, z) in zip(atoms, coordinates, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _normalized_condition(definition) -> float:
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    singular = np.linalg.svd(rows, compute_uv=False)
    return float(singular[0] / singular[-1])


def _angle_degrees(
    coordinates: np.ndarray,
    atoms: tuple[int, int, int],
) -> float:
    left, center, right = (atom - 1 for atom in atoms)
    first = coordinates[left] - coordinates[center]
    second = coordinates[right] - coordinates[center]
    cosine = float(
        np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    )
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _write_transition_state_sonic(
    source: Path,
    xyzin: Path,
    *,
    symmetrize: bool = False,
):
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
    return write_gicforge_build_sections(
        xyzin,
        fragment_context="transition_state",
        symmetrize=symmetrize,
    )


def test_non_c1_minimum_like_ts_keeps_symmetry_adapted_torsions(
    tmp_path: Path,
) -> None:
    """An exploitation chart may not restore native, unlabelled torsions."""

    source = _write_xyz(
        tmp_path / "c2-butadiene-torsional-ts.xyz",
        ("C", "C", "C", "H", "H", "C", "H", "H", "H", "H"),
        np.asarray(
            [
                (1.68264251, 0.35481178, -0.13026850),
                (0.66183988, -0.37905580, 0.29750390),
                (-0.66183992, -0.37905634, -0.29750311),
                (2.64784945, 0.31928820, 0.34551022),
                (1.59193064, 1.01416096, -0.97750652),
                (-1.68264248, 0.35481223, 0.13026776),
                (-1.59193053, 1.01416316, 0.97750442),
                (-2.64784942, 0.31928777, -0.34551088),
                (0.79466637, -1.04453580, 1.14129424),
                (-0.79466648, -1.04453808, -1.14129207),
            ],
            dtype=float,
        ),
    )
    definition = _write_transition_state_sonic(
        source,
        tmp_path / "c2-butadiene-torsional-ts.xyzin",
        symmetrize=True,
    )

    assert definition.point_group == "C2"
    assert definition.rank == definition.target_rank == len(definition.gics) == 24
    assert Counter(gic.irrep for gic in definition.gics) == Counter(
        {"A": 13, "B": 11}
    )
    assert all(gic.irrep != "UNASSIGNED" for gic in definition.gics)
    assert any(gic.family == "TORSION" for gic in definition.gics)
    assert (
        "TS_EXOCYCLIC_TORSIONS SYMMETRY_ADAPTED POINT_GROUP=C2"
        in definition.semantic_diagnostics
    )


def test_ts_macrofamilies_are_owned_by_the_frozen_atlas(tmp_path: Path) -> None:
    target = tmp_path / "24_h2cnh.xyzin"
    preprocess_to_enriched_xyz(BAKER_TS_GEOMETRIES / "24_h2cnh.xyz", target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_transition_state_geometry_contract_from_xyzin(target)
    atlas = read_oracle_coordinate_atlas_contract(target)

    substitution_blocks = tuple(
        block for block in atlas.family_compatibility if block.substitutions
    )
    assert substitution_blocks
    assert all(block.condition_trigger == 10.0 for block in substitution_blocks)
    assert all(block.minimum_relative_gain == 0.05 for block in substitution_blocks)
    assert all(block.salc_algorithm_id != "NONE" for block in substitution_blocks)
    radial = next(block for block in substitution_blocks if block.block_id == "TS_RADIAL")
    assert radial.block_id == "TS_RADIAL"
    assert {"STRETCH", "TS_REACTION_DISTANCE"}.issubset(radial.families)


@pytest.mark.parametrize(
    "source",
    tuple(
        source
        for source in sorted(BAKER_TS_GEOMETRIES.glob("*.xyz"))
        if source.stem not in BAKER_TS_RESCUED_SOOP
    ),
    ids=lambda path: path.stem,
)
def test_all_baker_ts_build_exact_finite_gaussian_charts(
    tmp_path: Path,
    source: Path,
) -> None:
    definition = _write_transition_state_sonic(
        source,
        tmp_path / f"{source.stem}.xyzin",
        symmetrize=True,
    )
    geometry = read_xyz(source)
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    norms = np.linalg.norm(rows, axis=1)
    gaussian_lines = gaussian_gic_lines_from_xyzin(
        tmp_path / f"{source.stem}.xyzin",
        freeze_non_total=False,
    )
    gaussian_input = tmp_path / f"{source.stem}.gjf"
    write_gicforge_gaussian_input(
        tmp_path / f"{source.stem}.xyzin",
        gaussian_input,
        g16_compatibility=False,
    )
    validate_gaussian_readallgic_input(gaussian_input)
    serialized_geometry = read_gaussian_input(gaussian_input)
    serialized_text = gaussian_input.read_text(encoding="utf-8")

    assert definition.rank == definition.target_rank == len(definition.gics)
    assert len(gaussian_lines) == len(definition.gics)
    assert all("Value=" not in line for line in gaussian_lines)
    assert all("(Frozen)" not in line for line in gaussian_lines)
    assert "(Frozen)" not in serialized_text
    assert serialized_geometry.atoms == geometry.atoms
    assert np.allclose(
        serialized_geometry.coordinates_angstrom,
        definition.reference_coordinates_angstrom,
        rtol=0.0,
        atol=5.1e-9,
    )
    source_coordinates = np.asarray(geometry.coordinates_angstrom, dtype=float)
    serialized_coordinates = np.asarray(
        serialized_geometry.coordinates_angstrom,
        dtype=float,
    )
    source_distances = np.linalg.norm(
        source_coordinates[:, None, :] - source_coordinates[None, :, :],
        axis=2,
    )
    serialized_distances = np.linalg.norm(
        serialized_coordinates[:, None, :] - serialized_coordinates[None, :, :],
        axis=2,
    )
    # ORACLE may choose a deterministic rigid Cartesian frame.  The molecular
    # geometry itself must remain identical to the Baker source, including the
    # explicitly conditioned 130-degree TS11 source within its stored precision.
    assert np.allclose(
        serialized_distances,
        source_distances,
        rtol=0.0,
        atol=5.0e-7,
    )
    physical_labels = tuple(
        match.group(1)
        for line in gaussian_lines
        if (match := re.match(r"\s*([A-Za-z][A-Za-z0-9_]*)", line))
    )
    assert all(
        re.search(rf"(?m)^{re.escape(label)}(?:\(|\s*=)", serialized_text)
        for label in physical_labels
    )

    assert np.all(np.isfinite(rows))
    assert np.all(norms > 0.0)
    assert _normalized_condition(definition) < 100.0
    reaction_primitive_ids = {
        primitive.identifier
        for primitive in definition.primitives
        if primitive.family == "TS_REACTION_DISTANCE"
    }
    assert all(
        not reaction_primitive_ids.intersection(
            primitive_id for primitive_id, _coefficient in gic.coefficients
        )
        for gic in definition.gics
        if gic.family != "TS_REACTION_DISTANCE"
    )
    reaction_owners = tuple(
        gic
        for gic in definition.gics
        if reaction_primitive_ids.intersection(
            primitive_id for primitive_id, _coefficient in gic.coefficients
        )
    )
    assert len(reaction_owners) == len(reaction_primitive_ids)
    assert all(gic.family == "TS_REACTION_DISTANCE" for gic in reaction_owners)
    atlas = read_oracle_coordinate_atlas_contract(
        tmp_path / f"{source.stem}.xyzin"
    )
    reactive_atoms = {
        atom for zone in atlas.reactive_zones for atom in zone.atoms
    }
    selected_ids = {
        primitive_id
        for gic in definition.gics
        for primitive_id, coefficient in (
            gic.coefficients or ((gic.primitive_id, 1.0),)
        )
        if abs(float(coefficient)) > 1.0e-14
    }
    selected_primitives = tuple(
        primitive
        for primitive in definition.primitives
        if primitive.identifier in selected_ids
        and reactive_atoms.intersection(primitive.atoms)
    )
    assert not any(primitive.function == "L" for primitive in selected_primitives)
    assert all(
        _angle_degrees(source_coordinates, primitive.atoms)
        < LINEAR_ANGLE_DEGREES
        for primitive in selected_primitives
        if primitive.function == "A"
    )
    assert all(
        max(
            _angle_degrees(source_coordinates, primitive.atoms[:3]),
            _angle_degrees(source_coordinates, primitive.atoms[1:]),
        )
        < LINEAR_ANGLE_DEGREES
        for primitive in selected_primitives
        if primitive.function == "D"
    )
    chart_diagnostics = tuple(
        item
        for item in definition.semantic_diagnostics
        if item.startswith("TS_CHART_CONDITIONING ")
    )
    assert len(chart_diagnostics) == 1
    match = re.fullmatch(
        r"TS_CHART_CONDITIONING INITIAL=(?P<initial>[^ ]+) "
        r"FINAL=(?P<final>[^ ]+) CONDITION_TRIGGER=10 "
        r"MINIMUM_RELATIVE_GAIN=0.05 SELECTED=(?P<selected>LOCAL|CONDITIONED)",
        chart_diagnostics[0],
    )
    assert match is not None
    initial = float(match.group("initial"))
    final = float(match.group("final"))
    assert final <= initial + 1.0e-12
    assert match.group("selected") == ("CONDITIONED" if final < initial else "LOCAL")
    assert all(
        diagnostic.startswith("GLOBAL_RANK_REVEALING_PROJECTOR COMPLETION=")
        or diagnostic == "PARTITION_QUOTA_RANK_REVEALING_PROJECTOR"
        for diagnostic in definition.fallback_diagnostics
    )
    reference_coordinates = np.asarray(definition.reference_coordinates_angstrom)
    source_coordinates = np.asarray(geometry.coordinates_angstrom)
    reference_distances = np.linalg.norm(
        reference_coordinates[:, None, :] - reference_coordinates[None, :, :],
        axis=2,
    )
    source_distances = np.linalg.norm(
        source_coordinates[:, None, :] - source_coordinates[None, :, :],
        axis=2,
    )
    assert np.allclose(
        reference_distances,
        source_distances,
        rtol=0.0,
        atol=2.0e-6,
    )


@pytest.mark.parametrize(
    "source",
    tuple(
        source
        for source in sorted(BAKER_TS_GEOMETRIES.glob("*.xyz"))
        if source.stem in BAKER_TS_RESCUED_SOOP
    ),
    ids=lambda path: path.stem,
)
def test_baker_ring_ts_now_builds_full_rank_soop_chart(
    tmp_path: Path,
    source: Path,
) -> None:
    """The recovered SOOP pool must give a complete, conditioned chart."""

    definition = _write_transition_state_sonic(
        source,
        tmp_path / f"{source.stem}.xyzin",
        symmetrize=True,
    )
    assert definition.rank == definition.target_rank == len(definition.gics)
    assert _normalized_condition(definition) < MAX_NORMALIZED_SONIC_CONDITION
    assert not definition.fallback_diagnostics


@pytest.mark.parametrize("context", ("minimum", "exploration"))
def test_ts_salc_alternative_conditioning_is_not_used_by_non_ts_paths(
    tmp_path: Path,
    context: str,
) -> None:
    source = _write_xyz(
        tmp_path / f"water-{context}.xyz",
        ("O", "H", "H"),
        np.asarray(
            ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)),
            dtype=float,
        ),
    )
    xyzin = tmp_path / f"water-{context}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        fragment_context=context,
        symmetrize=True,
    )

    assert not any(
        line.startswith(("TS_CHART_CONDITIONING ", "TS_SALC_BLOCK_CONDITIONING "))
        for line in definition.semantic_diagnostics
    )


def test_baker_02_keeps_local_radial_chart_below_condition_trigger(
    tmp_path: Path,
) -> None:
    definition = _write_transition_state_sonic(
        BAKER_TS_GEOMETRIES / "02_hcch.xyz",
        tmp_path / "02_hcch.xyzin",
        symmetrize=True,
    )
    radial = tuple(
        gic
        for gic in definition.gics
        if gic.family in {"STRETCH", "TS_REACTION_DISTANCE"}
    )

    assert len(radial) == 3
    assert tuple(gic.family for gic in radial) == (
        "STRETCH",
        "STRETCH",
        "TS_REACTION_DISTANCE",
    )
    reaction_ids = {
        primitive.identifier
        for primitive in definition.primitives
        if primitive.family == "TS_REACTION_DISTANCE"
    }
    assert {
        primitive_id
        for primitive_id, _coefficient in radial[-1].coefficients
    }.issubset(reaction_ids)
    diagnostic = next(
        line
        for line in definition.semantic_diagnostics
        if line.startswith("TS_CHART_CONDITIONING ")
    )
    assert "CONDITION_TRIGGER=10" in diagnostic
    assert "MINIMUM_RELATIVE_GAIN=0.05" in diagnostic
    assert "SELECTED=LOCAL" in diagnostic


def test_baker_09_keeps_pure_reaction_rows_without_unneeded_conditioning(
    tmp_path: Path,
) -> None:
    definition = _write_transition_state_sonic(
        BAKER_TS_GEOMETRIES / "09_parentdieslalder.xyz",
        tmp_path / "09_parentdieslalder.xyzin",
        symmetrize=True,
    )
    reaction_ids = {
        primitive.identifier
        for primitive in definition.primitives
        if primitive.family == "TS_REACTION_DISTANCE"
    }
    reaction_gics = tuple(
        gic for gic in definition.gics if gic.family == "TS_REACTION_DISTANCE"
    )

    assert len(reaction_gics) == 2
    assert all(
        {primitive_id for primitive_id, _coefficient in gic.coefficients}
        & reaction_ids
        for gic in reaction_gics
    )
    assert all(
        {primitive_id for primitive_id, _coefficient in gic.coefficients}
        <= reaction_ids
        for gic in reaction_gics
    )
    assert not any(
        line.startswith("TS_SALC_BLOCK_CONDITIONING ")
        for line in definition.semantic_diagnostics
    )
    diagnostic = next(
        line
        for line in definition.semantic_diagnostics
        if line.startswith("TS_CHART_CONDITIONING ")
    )
    match = re.fullmatch(
        r"TS_CHART_CONDITIONING INITIAL=(?P<initial>[^ ]+) "
        r"FINAL=(?P<final>[^ ]+) CONDITION_TRIGGER=10 "
        r"MINIMUM_RELATIVE_GAIN=0.05 SELECTED=LOCAL",
        diagnostic,
    )
    assert match is not None
    assert float(match.group("final")) == pytest.approx(float(match.group("initial")))
    assert float(match.group("initial")) < 10.0


def test_ts_caller_cannot_override_oracle_torsion_prescription(tmp_path: Path) -> None:
    source = BAKER_TS_GEOMETRIES / "02_hcch.xyz"
    xyzin = tmp_path / "02_hcch.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    contract = write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)

    assert dict(contract.descriptors)["SEPARATE_EXOCYCLIC_TORSIONS"] == "FALSE"
    with pytest.raises(GICForgeContractError, match="cannot override the ORACLE"):
        write_gicforge_build_sections(
            xyzin,
            fragment_context="transition_state",
            separate_exocyclic_torsions=True,
        )


def test_ring_closure_keeps_forming_edge_distance_only(
    tmp_path: Path,
) -> None:
    """A forming edge must not manufacture valence rows around an artificial ring."""

    source = BAKER_TS_GEOMETRIES / "08_formyloxyethyl.xyz"
    xyzin = tmp_path / "08_formyloxyethyl.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    contract = write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        fragment_context="transition_state",
    )

    assert contract.category_id == "RING_CLOSURE"
    assert tuple(record.atoms for record in contract.prescribed_pseudobonds) == ((1, 5),)
    assert dict(contract.descriptors)["DISTANCE_ONLY_KERNEL_EDGES"] == "1-5"
    assert not definition.pseudo_bonds
    assert definition.rank == definition.target_rank == 24
    assert _normalized_condition(definition) < 100.0
    reaction_gics = tuple(
        gic for gic in definition.gics if gic.family == "TS_REACTION_DISTANCE"
    )
    assert len(reaction_gics) == 1
    assert len(reaction_gics[0].coefficients) == 1
    reaction_primitive = reaction_gics[0].coefficients[0][0]
    assert all(
        reaction_primitive not in {primitive_id for primitive_id, _coefficient in gic.coefficients}
        for gic in definition.gics
        if gic.family != "TS_REACTION_DISTANCE"
    )


@pytest.mark.parametrize(
    ("filename", "expected_rank", "distance_only_pair"),
    (
        ("09_parentdieslalder.xyz", 42, (2, 6)),
        ("17_claisen.xyz", 36, (3, 4)),
    ),
)
def test_cyclic_multibond_ts_preserves_nonspanning_kernel_arms_as_distances_only(
    tmp_path: Path,
    filename: str,
    expected_rank: int,
    distance_only_pair: tuple[int, int],
) -> None:
    """Every forming arm is represented without manufacturing a valence cycle."""

    source = BAKER_TS_GEOMETRIES / filename
    xyzin = tmp_path / filename.replace(".xyz", ".xyzin")
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    contract = write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        fragment_context="transition_state",
    )

    descriptors = dict(contract.descriptors)
    assert contract.category_id == "CYCLIC_MULTIBOND"
    assert descriptors["DISTANCE_ONLY_KERNEL_EDGES"] == (
        f"{distance_only_pair[0]}-{distance_only_pair[1]}"
    )
    assert distance_only_pair not in {record.atoms for record in contract.prescribed_pseudobonds}
    assert definition.rank == definition.target_rank == expected_rank
    distance_rows = [
        primitive
        for primitive in definition.primitives
        if primitive.function == "R" and primitive.atoms == distance_only_pair
    ]
    assert len(distance_rows) == 1
    assert distance_rows[0].provenance == "ORACLE_TS_CONTRACT"
    assert distance_rows[0].family == "TS_REACTION_DISTANCE"
    assert distance_rows[0].semantic_type == "REACTION_DISTANCE"


def test_diels_alder_projector_closes_exact_irrep_quotas_without_primitive_completion(
    tmp_path: Path,
) -> None:
    """The global projector must satisfy exact irrep quotas without raw-row padding."""

    definition = _write_transition_state_sonic(
        BAKER_TS_GEOMETRIES / "09_parentdieslalder.xyz",
        tmp_path / "09_parentdieslalder.xyzin",
        symmetrize=True,
    )

    assert definition.rank == definition.target_rank == 42
    assert definition.reduction_diagnostics is not None
    assert sum(gic.family == "TS_REACTION_DISTANCE" for gic in definition.gics) == 2
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.policy == (
        "HOMOGENEOUS_TYPE_BLOCK_POINT_GROUP_PROJECTOR"
    )
    assert definition.symmetry_diagnostics.status == (
        "APPLIED_PARTITION_QUOTA_RANK_REVEALING"
    )
    assert definition.fallback_diagnostics == (
        "PARTITION_QUOTA_RANK_REVEALING_PROJECTOR",
    )
    assert all(
        group.signature.startswith("CARTESIAN_BROWS_OPS=")
        for group in definition.symmetry_diagnostics.groups
    )
    balanced_out_of_plane = tuple(
        gic for gic in definition.gics if gic.family == "OUT_OF_PLANE"
    )
    assert len(balanced_out_of_plane) == 4
    assert all(len(gic.coefficients) == 1 for gic in balanced_out_of_plane)
    primitive_by_id = {item.identifier: item for item in definition.primitives}
    assert all(
        primitive_by_id[gic.primitive_id].function == "SOOP"
        for gic in balanced_out_of_plane
    )
    assert _normalized_condition(definition) < 20.0
    assert not any(
        "(Frozen)" in line for line in gaussian_gic_lines_from_xyzin(
            tmp_path / "09_parentdieslalder.xyzin"
        )
    )


def test_claisen_ts_keeps_selected_local_torsion_complement(tmp_path: Path) -> None:
    """Reactive pseudobonds must not activate the weak-complex SVD fallback."""

    definition = _write_transition_state_sonic(
        BAKER_TS_GEOMETRIES / "17_claisen.xyz",
        tmp_path / "17_claisen.xyzin",
        symmetrize=True,
    )

    torsions = tuple(gic for gic in definition.gics if gic.family == "TORSION")
    assert definition.rank == definition.target_rank == 36
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.policy == "ORACLE_TYPE_BLOCK_SUM_AND_DIFFERENCE"
    assert {"ATorsS001", "ATorsD001"}.issubset(gic.name for gic in torsions)
    assert all(not gic.name.startswith("ATorsM") for gic in torsions)
    assert max(len(gic.coefficients) for gic in torsions) == 3
    assert _normalized_condition(definition) < 100.0
    assert not definition.fallback_diagnostics
    diagnostic = next(
        line
        for line in definition.semantic_diagnostics
        if line.startswith("TS_SALC_BLOCK_CONDITIONING ")
    )
    assert "BLOCK=INTERNAL::BEND" in diagnostic
    assert "SELECTED=CONDITIONED REASON=MATERIAL_RELATIVE_GAIN" in diagnostic


def test_planar_ring_export_keeps_cartesian_puckers_at_zero_amplitude(tmp_path: Path) -> None:
    """Baker-TS #10 must not export the undefined polar chart ATAN2(0,0)."""

    source = _write_xyz(
        tmp_path / "10_tetrazine.xyz",
        ("N", "N", "C", "C", "N", "N", "H", "H"),
        np.asarray(
            [
                (0.000000, 0.000000, 0.000000),
                (0.000000, 0.000000, 1.200000),
                (1.299038, 0.000000, -0.750000),
                (1.299038, 0.000000, 1.950000),
                (2.338269, 0.000000, -0.150000),
                (2.338269, 0.000000, 1.350000),
                (1.299038, 0.000000, -1.830000),
                (1.299038, 0.000000, 3.030000),
            ],
            dtype=float,
        ),
    )
    xyzin = tmp_path / "10_tetrazine.xyzin"
    definition = write_sonic_build_sections_from_cartesian(source, xyzin, symmetrize=True)
    lines = gaussian_gic_lines_from_xyzin(xyzin, freeze_non_total=False)

    assert definition.rank == definition.target_rank == 18
    assert not any(line.startswith(("QPck", "PhiP")) for line in lines)
    pucker_lines = [line for line in lines if "RPck" in line]
    assert len(pucker_lines) == 3
    assert all("(Inactive)" not in line and "(Frozen)" not in line for line in pucker_lines)
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    assert all(
        primitive_by_id[gic.primitive_id].function == "SOOP"
        for gic in definition.gics
        if gic.family == "RING_PUCKER_COMPONENT"
    )


def test_xy3_angular_salc_is_independent_of_xy3_torsion_option(tmp_path: Path) -> None:
    """Baker-TS #18 retains a full-rank analytic C3v chart after its old failure step."""

    source = _write_xyz(
        tmp_path / "18_silyene_insertion.xyz",
        ("C", "C", "Si", "H", "H", "H", "H", "H", "H", "H", "H"),
        np.asarray(
            [
                (0.000000, 0.000000, 0.000000),
                (0.000000, 0.000000, 1.520000),
                (2.006545, 0.000000, 2.644179),
                (0.422061, 0.910502, -0.450390),
                (0.459439, -0.873991, -0.461688),
                (-1.051651, -0.019825, -0.354596),
                (-0.547586, 0.879391, 1.858999),
                (-0.559830, -0.877067, 1.876854),
                (2.812789, -1.154016, 2.187433),
                (1.220827, 0.893189, 1.730472),
                (1.749593, -0.143498, 4.094622),
            ],
            dtype=float,
        ),
    )
    definition = write_sonic_build_sections_from_cartesian(
        source,
        tmp_path / "18_silyene_insertion.xyzin",
        symmetrize=True,
        xy3_torsions=False,
    )
    # Last readable geometry from the failed pre-correction GDV trajectory.
    evolved = np.asarray(
        [
            (1.871742, -0.363230, 0.014522),
            (0.725961, 0.626440, -0.092495),
            (-1.429087, -0.156416, 0.087966),
            (1.953221, -0.841865, 1.002278),
            (1.866404, -1.139140, -0.754638),
            (2.830983, 0.174112, -0.124100),
            (0.862851, 1.419312, 0.647134),
            (0.736411, 1.107367, -1.081263),
            (-1.451619, -1.195880, -0.970017),
            (-0.163406, 0.062571, 0.866161),
            (-2.213841, 1.024091, -0.349251),
        ],
        dtype=float,
    )
    matrix = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=evolved).rows,
        dtype=float,
    )
    normalized = matrix / np.linalg.norm(matrix, axis=1)[:, None]
    singular = np.linalg.svd(normalized, compute_uv=False)

    assert definition.rank == definition.target_rank == 27
    assert any(gic.name.startswith("ARock") for gic in definition.gics)
    assert any(gic.name.startswith("ASymD") for gic in definition.gics)
    assert np.linalg.matrix_rank(normalized, tol=1.0e-8 * singular[0]) == 27
    assert singular[0] / singular[-1] < MAX_NORMALIZED_SONIC_CONDITION


def test_exploitation_keeps_non_total_torsions_active_but_exploration_freezes_them(
    tmp_path: Path,
) -> None:
    """Hard torsion freezes belong to exploration, not minimum/TS exploitation."""

    source = _write_xyz(
        tmp_path / "11_trans_butadiene.xyz",
        ("C", "C", "C", "C", "H", "H", "H", "H", "H", "H"),
        np.asarray(
            [
                (0.000000, 0.000000, 0.000000),
                (0.000000, 0.000000, 1.467000),
                (1.094330, 0.000000, -0.738135),
                (-1.028333, 0.374283, 2.205135),
                (-0.925741, 0.000000, -0.556241),
                (0.869912, -0.316622, 2.023241),
                (1.000114, 0.000000, -1.815021),
                (2.074955, 0.000000, -0.280862),
                (-0.939800, 0.342059, 3.282021),
                (-1.949820, 0.709676, 1.747862),
            ],
            dtype=float,
        ),
    )

    exported: dict[str, list[str]] = {}
    for context in ("minimum", "transition_state", "exploration"):
        xyzin = tmp_path / f"11_trans_butadiene_{context}.xyzin"
        preprocess_to_enriched_xyz(source, xyzin)
        write_fragment_build_section(xyzin)
        write_validation_section(xyzin)
        if context == "transition_state":
            write_oracle_sonic_contract_from_xyzin(xyzin)
            write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
        write_gicforge_build_sections(
            xyzin,
            fragment_context=context,
            symmetrize=True,
        )
        exported[context] = gaussian_gic_lines_from_xyzin(xyzin)

    for context in ("minimum", "transition_state"):
        torsions = [line for line in exported[context] if "Tors" in line]
        assert torsions
        assert all("(Frozen)" not in line for line in torsions)
    exploration_torsions = [line for line in exported["exploration"] if "Tors" in line]
    assert exploration_torsions
    assert any("(Frozen)" in line for line in exploration_torsions)


def test_baker_16_preserves_oracle_proton_transfer_contacts(tmp_path: Path) -> None:
    source = _write_xyz(
        tmp_path / "16_h2po4.xyz",
        ("P", "O", "O", "O", "O", "H", "H"),
        np.asarray(
            [
                (0.29015481, 0.01099109, 0.16485811),
                (1.01654266, -1.22527023, -0.11013034),
                (1.09531523, 1.15295642, -0.25850079),
                (-1.42197048, 0.00560867, -0.82962489),
                (-1.03056820, 0.10370346, 0.95143014),
                (-1.50260694, -0.80537727, -1.31778380),
                (-2.00617117, -0.11970116, 0.16964455),
            ],
            dtype=float,
        ),
    )
    definition = _write_transition_state_sonic(
        source,
        tmp_path / "16_h2po4.xyzin",
        symmetrize=True,
    )
    lines = gaussian_gic_lines_from_xyzin(
        tmp_path / "16_h2po4.xyzin",
        freeze_non_total=False,
    )

    assert definition.rank == definition.target_rank == len(definition.gics) == 15
    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert tuple(zip(definition.pseudo_bonds, definition.pseudo_bond_kinds)) == (
        ((1, 4), "ORACLE_TS_FORMING_WEAK_ACYCLIC"),
        ((5, 7), "ORACLE_TS_FORMING_EXTENDED_COVALENT"),
    )
    assert {
        primitive.atoms
        for primitive in definition.primitives
        if primitive.family == "TS_REACTION_DISTANCE"
    } == {(1, 4), (4, 7), (5, 7)}
    assert not any(line.startswith(("F001=", "F002=", "F003=")) for line in lines)
    assert not any(primitive.function in {"FTRANS", "FROT"} for primitive in definition.primitives)
    topology = section_content(read_sectioned_lines(tmp_path / "16_h2po4.xyzin"), "TOPOLOGY")
    assert "[TRANSITIONAL_CONTACTS]" in topology
    assert "1 4 KIND=WEAK_ACYCLIC" in topology
    assert "4 7 KIND=WEAK_ACYCLIC" in topology
    assert _normalized_condition(definition) < 100.0
    assert not definition.fallback_diagnostics
    assert any(
        diagnostic.startswith("TS_SALC_BLOCK_CONDITIONING BLOCK=")
        and "SELECTED=CONDITIONED REASON=MATERIAL_RELATIVE_GAIN" in diagnostic
        for diagnostic in definition.semantic_diagnostics
    )
def test_baker_24_uses_dimension_aware_singleton_fragment_chart(tmp_path: Path) -> None:
    source = _write_xyz(
        tmp_path / "24_h2cnh.xyz",
        ("H", "N", "C", "H", "H"),
        np.asarray(
            [
                (1.05037039, 0.75849570, 0.34819232),
                (0.55730263, -0.01650550, -0.04710167),
                (-0.64265799, -0.02562688, -0.05031200),
                (0.01286419, -0.96550192, 0.56362960),
                (-1.14955828, 0.74177360, 0.34230693),
            ],
            dtype=float,
        ),
    )
    xyzin = tmp_path / "24_h2cnh.xyzin"
    definition = _write_transition_state_sonic(source, xyzin)
    lines = gaussian_gic_lines_from_xyzin(xyzin, freeze_non_total=False)

    assert definition.rank == definition.target_rank == len(definition.gics) == 9
    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert tuple(zip(definition.pseudo_bonds, definition.pseudo_bond_kinds)) == (
        ((3, 4), "ORACLE_TS_FORMING_EXTENDED_COVALENT"),
    )
    assert {
        primitive.atoms
        for primitive in definition.primitives
        if primitive.family == "TS_REACTION_DISTANCE"
    } == {(2, 4), (3, 4)}
    assert not any(primitive.function in {"FTRANS", "FROT"} for primitive in definition.primitives)
    assert not any(line.startswith(("F001=", "F002=")) for line in lines)
    # The two explicit TS reaction distances close the reactive local space;
    # no additional out-of-plane coordinate is required in this exact-rank
    # chart.
    assert not any(primitive.function in {"U", "SOOP"} for primitive in definition.primitives)
    assert _normalized_condition(definition) < 5.0


def test_baker_14_avoids_linearizing_transfer_contact(tmp_path: Path) -> None:
    source = _write_xyz(
        tmp_path / "14_vinyl_alcohol.xyz",
        ("C", "C", "O", "H", "H", "H", "H"),
        np.asarray(
            [
                (0.000000, 0.000000, 0.000000),
                (0.000000, 0.000000, 1.430000),
                (1.125833, 0.000000, 2.080000),
                (-0.432873, -0.928299, -0.372802),
                (-0.512132, 0.887039, -0.372802),
                (-0.940376, 0.082272, 1.975000),
                (1.123609, 0.101897, 0.733853),
            ],
            dtype=float,
        ),
    )
    definition = _write_transition_state_sonic(
        source,
        tmp_path / "14_vinyl_alcohol.xyzin",
    )

    assert definition.rank == definition.target_rank == len(definition.gics) == 15
    assert tuple(zip(definition.pseudo_bonds, definition.pseudo_bond_kinds)) == (
        ((1, 7), "ORACLE_TS_FORMING_EXTENDED_COVALENT"),
    )
    assert (2, 7) not in definition.pseudo_bonds
    assert {
        primitive.atoms
        for primitive in definition.primitives
        if primitive.family == "TS_REACTION_DISTANCE"
    } == {(1, 7), (2, 7)}
    assert _normalized_condition(definition) < 10.0


def test_baker_15_excludes_linear_bends_from_oracle_reactive_zone(tmp_path: Path) -> None:
    source = _write_xyz(
        tmp_path / "15_hocl.xyz",
        ("O", "C", "Cl", "H"),
        np.asarray(
            [
                (1.48748492, 0.49111934, 0.0),
                (1.15178093, -0.62968520, 0.0),
                (-1.08503840, 0.04028814, 0.0),
                (0.82841478, -1.70929779, 0.0),
            ],
            dtype=float,
        ),
    )
    xyzin = tmp_path / "15_hocl.xyzin"
    definition = _write_transition_state_sonic(source, xyzin, symmetrize=True)
    lines = gaussian_gic_lines_from_xyzin(xyzin, freeze_non_total=False)
    matrix = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)

    atlas = read_oracle_coordinate_atlas_contract(xyzin)
    assert definition.rank == definition.target_rank == len(definition.gics) == 6
    assert np.linalg.matrix_rank(matrix, tol=1.0e-10) == 6
    assert atlas.reactive_zones[0].atoms == (2, 3)
    assert atlas.reactive_zones[0].excluded_primitive_functions == ("L",)
    assert not any(primitive.function == "L" for primitive in definition.primitives)
    assert [gic.irrep for gic in definition.gics if gic.family == "OUT_OF_PLANE"] == ["A''"]
    assert definition.symmetry_diagnostics is not None
    assert definition.symmetry_diagnostics.total_symmetric_gics == (
        "ApStr001",
        "ApStr002",
        "ApBend001",
        "ApBend002",
        "ApTSRe001",
    )
    assert not any("U(" in line or "H(" in line for line in lines)
    assert any(line.startswith("AppOuPl001 =") for line in lines)
    assert _normalized_condition(definition) < 2.0
    assert any(
        diagnostic.endswith("FUNCTIONS=L REMOVED=P005,P006")
        for diagnostic in definition.semantic_diagnostics
    )


def test_ts2_rebuild_uses_declared_reactive_support_after_linear_exclusion(
    tmp_path: Path,
) -> None:
    coordinates = np.asarray(
        [
            (0.4027585507691085, -0.0787109494287309, -0.000443095693938082),
            (-0.8710597679142209, -0.1156838983632984, 0.0002178386059965876),
            (0.01092400410466015, 1.146951084948388, -0.00004423017512947449),
            (1.491679552161239, -0.0473176421098489, 0.0005679084993631108),
        ],
        dtype=float,
    )
    source = _write_xyz(
        tmp_path / "02_hcch_rebuild.xyz",
        ("C", "C", "H", "H"),
        coordinates,
    )
    xyzin = tmp_path / "02_hcch_rebuild.xyzin"
    definition = _write_transition_state_sonic(source, xyzin, symmetrize=True)
    atlas = read_oracle_coordinate_atlas_contract(xyzin)

    assert definition.rank == definition.target_rank == len(definition.gics) == 6
    assert {
        item.graph_role
        for item in atlas.interactions
        if item.coordinate_role in {"REACTION_DISTANCE", "REACTION_DISTANCE_ONLY"}
    } == {"REACTIVE_SUPPORT"}
    assert not any(primitive.function == "L" for primitive in definition.primitives)
    assert any(
        diagnostic.startswith("ATLAS_REACTIVE_SUPPORT_COMPLETION ")
        and "RANK=4/6->6/6" in diagnostic
        for diagnostic in definition.semantic_diagnostics
    )
    assert [event.algorithm_id for event in definition.fallback_events] == [
        "ATLAS_REACTIVE_SUPPORT_GRAPH"
    ]
    assert _normalized_condition(definition) < 3.0


def test_ts2_runtime_rebuild_replaces_reactive_linear_pair_at_exact_rank(
    tmp_path: Path,
) -> None:
    coordinates = np.asarray(
        [
            (0.4437607627058321, -0.08318818536001654, -0.0001073446755302742),
            (-0.822113994958558, -0.04587985382085712, 0.00005233483736336404),
            (-0.117022796797384, 1.149791021230123, -0.000002494109576445383),
            (1.529653741156133, -0.1147942089411622, -0.0002443098365107632),
        ],
        dtype=float,
    )
    source = _write_xyz(
        tmp_path / "02_hcch_runtime_rebuild.xyz",
        ("C", "C", "H", "H"),
        coordinates,
    )
    xyzin = tmp_path / "02_hcch_runtime_rebuild.xyzin"
    with pytest.raises(SOOPMaterializationError) as captured:
        _write_transition_state_sonic(source, xyzin, symmetrize=True)
    # Contact-pose U rows are no longer exempted as active molecular
    # coordinates.  KEYMAKER receives the complete affected fragment and
    # routes it through symmetry-adapted Cartesian coordinates.
    assert captured.value.fragment_ids
    assert captured.value.atom_indices_zero_based == (0, 1, 2, 3)


def test_baker_20_excludes_oracle_reactive_linear_bend(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "20_hconh3.xyz",
        ("N", "C", "O", "H", "H", "H", "H"),
        np.asarray(
            [
                (1.45175087, 0.13152045, 0.0),
                (-0.45208950, -0.48117183, 0.0),
                (-1.28971749, 0.27730026, 0.0),
                (1.48160312, 1.16108798, 0.0),
                (0.34847509, -1.20608253, 0.0),
                (1.92775982, -0.22527049, 0.840842),
                (1.92775982, -0.22527049, -0.840842),
            ],
            dtype=float,
        ),
    )
    xyzin = tmp_path / "20_hconh3.xyzin"
    definition = _write_transition_state_sonic(source, xyzin)
    lines = gaussian_gic_lines_from_xyzin(xyzin, freeze_non_total=False)
    matrix = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)

    linears = tuple(primitive for primitive in definition.primitives if primitive.function == "L")
    assert definition.rank == definition.target_rank == len(definition.gics) == 15
    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert tuple(zip(definition.pseudo_bonds, definition.pseudo_bond_kinds)) == (
        ((1, 2), "ORACLE_TS_FORMING_EXTENDED_COVALENT"),
    )
    assert not any(primitive.function in {"FTRANS", "FROT"} for primitive in definition.primitives)
    assert np.linalg.matrix_rank(matrix, tol=1.0e-10) == 15
    assert linears == ()
    assert not any("L(" in line for line in lines)
    assert not any(line.startswith(("F001=", "F002=")) for line in lines)
    assert any(line.endswith(" = R(1,2)") for line in lines)
    assert _normalized_condition(definition) < 10.0
