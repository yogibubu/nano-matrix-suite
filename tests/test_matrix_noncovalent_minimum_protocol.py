from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    GEOMETRY_RIGID_FRAME_ONLY,
    MolecularGeometry,
    preprocess_to_enriched_xyz,
    read_enriched_xyz,
    read_geometry_identity_certificate,
    read_oracle_coordinate_atlas_contract,
    read_oracle_sonic_contract,
    write_oracle_sonic_contract,
    write_validation_section,
)
from matrix_fragments import write_fragment_build_section
from matrix_gaussian import (
    GaussianInputError,
    validate_gaussian_readallgic_input,
    write_gicforge_gaussian_input,
)
from matrix_gaussian.parsers import (
    _read_gaussian_input_block,
    read_gaussian_cartesian_input,
)
from matrix_gaussian.writers import (
    _evaluate_gaussian_gic_expression,
    _gaussian_base_label,
    _gaussian_definition,
    _gaussian_top_level_addends,
)
from matrix_oracle import (
    write_minimum_coordinate_atlas_contract,
    write_oracle_sonic_contract_from_xyzin,
)
from matrix_link import validate_link_onic_contract
from matrix_smith import write_gic_definition_from_oracle_contract
from matrix_smith.contracts import GICForgeContractError
from matrix_smith.coordinate_registry import FRAGMENT_BODY_PAIR_FUNCTIONS
from matrix_smith.definition import (
    _attach_chart_atlas,
    _parse_primitive_line,
    _primitive_line,
    validate_frozen_sonic_basis,
)
from matrix_smith.coordinate_diagnostics import (
    normalized_sonic_condition_diagnostics,
    sonic_condition_diagnostics,
)
from matrix_smith.evaluation import build_gic_b_matrix, evaluate_gic_values
from matrix_smith.evaluation import build_sparse_gic_b_matrix
from matrix_smith.minimum_sparse_certificate import certify_minimum_sparse_rows
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive


ROOT = Path(__file__).resolve().parents[1]
NONCOVALENT_MINIMUMS = (
    ROOT / "tests/fixtures/golden_corpus/formic_acid_water.xyz",
    ROOT / "benchmarks/seraph/microsolvation/uracil/uracil_1w_family_1.xyz",
    ROOT / "benchmarks/seraph/microsolvation/imidazole/imidazole_1w_family_3.xyz",
)
AROMATIC_RING_MODE_COUNTS = {
    "formic_acid_water": 0,
    "uracil_1w_family_1": 3,
    "imidazole_1w_family_3": 2,
}
PUBLICATION_NONCOVALENT_MINIMUMS = tuple(
    ROOT / "benchmarks/link/noncovalent_optimizer_publication" / f"{name}.xyz"
    for name in (
        "water_dimer",
        "methane_dimer",
        "ammonium_nitrate",
        "benzene_dimer",
    )
)


def _build_frozen_oracle_minimum(source: Path, xyzin: Path) -> GICDefinition:
    """Run the prescribed ORACLE-to-SMITH minimum construction sequence."""

    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    return write_gic_definition_from_oracle_contract(
        xyzin,
        symmetrize=True,
        scientific_path="MINIMUM",
    )


def test_minimum_sparse_certificate_matches_frozen_chart_rank(tmp_path):
    definition = _build_frozen_oracle_minimum(
        NONCOVALENT_MINIMUMS[0], tmp_path / "minimum.xyzin"
    )
    certificate = certify_minimum_sparse_rows(
        build_sparse_gic_b_matrix(definition), expected_rank=definition.target_rank
    )
    assert certificate.status == "PASS"
    assert certificate.structural_rank >= definition.target_rank


def _read_gic_block(path: Path) -> list[str]:
    lines: list[str] = []
    for raw_line in _read_gaussian_input_block(path).tail_lines:
        line = raw_line.strip()
        if not line:
            if lines:
                break
            continue
        if _gaussian_definition(line) is not None:
            lines.append(line)
    return lines


@pytest.mark.parametrize("source", NONCOVALENT_MINIMUMS, ids=lambda path: path.stem)
def test_real_noncovalent_minimums_have_parser_safe_identity_exports(
    source: Path,
    tmp_path: Path,
) -> None:
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    xyzin = tmp_path / f"{source.stem}.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    output = tmp_path / f"{source.stem}.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        output,
        route="#p hf/sto-3g opt=readallgic",
    )
    explicit_native = tmp_path / f"{source.stem}.explicit-native.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        explicit_native,
        route="#p hf/sto-3g opt=readallgic",
        g16_compatibility=False,
    )

    assert validate_gaussian_readallgic_input(output, reference_xyzin=xyzin)
    assert output.read_bytes() == explicit_native.read_bytes()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_digest
    assert definition.rank == definition.target_rank == len(definition.gics)
    assert validate_link_onic_contract(xyzin, definition=definition).status == "PASS"
    assert "SCIENTIFIC_PATH MINIMUM" in definition.semantic_diagnostics
    identity = read_geometry_identity_certificate(xyzin)
    assert identity.relation == GEOMETRY_RIGID_FRAME_ONLY
    assert identity.pair_distance_max_error_angstrom <= identity.rigid_tolerance_angstrom
    assert not any(
        record.startswith("SCIENTIFIC_PATH TRANSITION_STATE")
        for record in definition.semantic_diagnostics
    )
    assert not any(gic.family == "TS_REACTION_DISTANCE" for gic in definition.gics)

    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    ring_gics = tuple(
        gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"
    )
    assert len(ring_gics) == AROMATIC_RING_MODE_COUNTS[source.stem]
    assert all(
        primitive_by_id[primitive_id].function == "SOOP"
        for gic in ring_gics
        for primitive_id, _coefficient in gic.coefficients
    )
    if ring_gics:
        assert any(
            "MODEL=AROMATIC_LOCAL_OUT_OF_PLANE" in record
            for record in definition.ring_puckering_diagnostics
        )
        assert any(
            record.startswith("RING_PHASE_CHART ")
            and " CHART=RING_CARTESIAN_COMPONENTS " in record
            for record in definition.semantic_diagnostics
        )

    gic_lines = _read_gic_block(output)
    parsed = [_gaussian_definition(line) for line in gic_lines]
    assert parsed and all(item is not None for item in parsed)
    assert all(len(_gaussian_base_label(item[0])) <= 11 for item in parsed)
    assert all(len(_gaussian_top_level_addends(item[1])) <= 8 for item in parsed)
    if ring_gics:
        assert any("X(" in item[1] for item in parsed)
        assert not any(
            _gaussian_base_label(item[0]).startswith(("QPck", "PhiP"))
            for item in parsed
        )

    source_geometry = read_enriched_xyz(source)
    exported_geometry = read_gaussian_cartesian_input(output)
    assert tuple(exported_geometry.atoms) == tuple(source_geometry.atoms)
    assert np.allclose(
        exported_geometry.coordinates_angstrom,
        definition.reference_coordinates_angstrom,
        rtol=0.0,
        atol=5.0e-9,
    )


@pytest.mark.parametrize(
    ("source", "ring_atoms", "expected_modes"),
    (
        (NONCOVALENT_MINIMUMS[1], (1, 2, 3, 4, 5, 6), 3),
        (NONCOVALENT_MINIMUMS[2], (1, 4, 3, 2, 9), 2),
    ),
    ids=("nonplanar-uracil", "nonplanar-imidazole"),
)
def test_nonplanar_aromatic_minimums_keep_complete_native_u_salc_blocks(
    tmp_path: Path,
    source: Path,
    ring_atoms: tuple[int, ...],
    expected_modes: int,
) -> None:
    source_geometry = read_enriched_xyz(source)
    coordinates = np.asarray(source_geometry.coordinates_angstrom, dtype=float).copy()
    indices = np.asarray(tuple(atom - 1 for atom in ring_atoms), dtype=int)
    centered = coordinates[indices] - np.mean(coordinates[indices], axis=0)
    normal = np.linalg.svd(centered, full_matrices=False)[2][-1]
    coordinates[indices[0]] += 2.0e-3 * normal
    distorted = MolecularGeometry(
        atoms=source_geometry.atoms,
        coordinates_angstrom=coordinates,
        comment="nonplanar aromatic local-U regression",
    )
    distorted_source = tmp_path / f"{source.stem}-nonplanar.xyz"
    distorted_source.write_text("\n".join(distorted.xyz_lines()) + "\n", encoding="utf-8")

    xyzin = tmp_path / f"{source.stem}-nonplanar.xyzin"
    preprocess_to_enriched_xyz(
        distorted_source,
        xyzin,
        cartesian_symmetrization="retain",
    )
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    definition = write_gic_definition_from_oracle_contract(
        xyzin,
        symmetrize=True,
        scientific_path="MINIMUM",
    )

    ring_gics = tuple(
        gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"
    )
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    assert definition.rank == definition.target_rank == len(definition.gics)
    assert len(ring_gics) == expected_modes
    assert all(
        primitive_by_id[primitive_id].function == "SOOP"
        for gic in ring_gics
        for primitive_id, _coefficient in gic.coefficients
    )
    assert not any(primitive.function == "RPU" for primitive in definition.primitives)

    output = tmp_path / f"{source.stem}-nonplanar.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        output,
        route="#p hf/sto-3g opt=readallgic",
    )
    assert validate_gaussian_readallgic_input(output, reference_xyzin=xyzin)

    assert "X(" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "source",
    PUBLICATION_NONCOVALENT_MINIMUMS,
    ids=lambda path: path.stem,
)
def test_disconnected_nonlinear_minimums_use_complete_atlas_interfragment_charts(
    source: Path,
    tmp_path: Path,
) -> None:
    xyzin = tmp_path / f"{source.stem}.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    atlas = read_oracle_coordinate_atlas_contract(xyzin)
    expected_pseudobonds = tuple(
        tuple(
            sorted(
                (
                    int(item.endpoint_a[1]),
                    int(item.endpoint_b[1]),
                )
            )
        )
        for item in atlas.interactions
        if item.pseudobond_policy == "REQUIRED"
        and item.endpoint_a[0] == item.endpoint_b[0] == "ATOM"
    )

    assert definition.rank == definition.target_rank == len(definition.gics)
    assert definition.pseudo_bonds == expected_pseudobonds
    families = Counter(gic.family for gic in definition.gics)
    assert families["PSEUDO_BOND_DISTANCE"] == len(expected_pseudobonds)
    assert definition.fragment_mode in {"PSEUDO_BONDS", "SPECIAL_COORDINATES"}
    assert sum(
        families[family]
        for family in (
            "PSEUDO_BOND_DISTANCE",
            "FRAG_DISTANCE",
            "FRAG_TRANSLATION",
            "FRAG_ORIENTATION",
        )
    ) == 6
    bodies = {body.body_id: set(body.atoms) for body in atlas.bodies}
    for primitive in definition.primitives:
        if primitive.function not in FRAGMENT_BODY_PAIR_FUNCTIONS:
            continue
        assert set(primitive.atoms) == bodies[primitive.refs[0]]
        assert set(primitive.ref_atoms) == bodies[primitive.refs[1]]

    output = tmp_path / f"{source.stem}.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        output,
        route="#p hf/sto-3g opt=readallgic",
        g16_compatibility=False,
    )
    assert validate_gaussian_readallgic_input(output, reference_xyzin=xyzin)

def test_water_pseudobond_contact_chart_is_regular_under_local_perturbations(
    tmp_path: Path,
) -> None:
    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    xyzin = tmp_path / "water_dimer.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    reference = np.asarray(definition.reference_coordinates_angstrom, dtype=float)

    assert definition.fragment_mode == "PSEUDO_BONDS"
    for seed in range(5):
        perturbation = np.random.default_rng(seed).normal(size=reference.shape)
        perturbation -= np.mean(perturbation, axis=0)
        perturbation *= 0.03 / np.max(np.abs(perturbation))
        rows = np.asarray(
            build_gic_b_matrix(
                definition,
                coordinates_angstrom=reference + perturbation,
            ).rows,
            dtype=float,
        )
        diagnostics = normalized_sonic_condition_diagnostics(
            rows,
            tolerance=1.0e-7,
            maximum_condition_number=100.0,
        )
        assert diagnostics["rank"] == definition.target_rank == 12
        assert diagnostics["condition_number"] < 5.0


def test_retained_quasi_symmetry_uses_global_irrep_projector(tmp_path: Path) -> None:
    source = tmp_path / "formamide_dimer_cyclic.xyz"
    source.write_text(
        """12
retained quasi-C2 cyclic formamide dimer
N -1.05364575651742 -1.24969372688492  0.00005386251270
H -1.72796324537557 -1.99372069090213 -0.00093919567422
H -0.05045224585875 -1.49308072353057  0.00048662359229
C -1.42833609954856  0.02234735675205  0.00016991288897
H -2.52245497050525  0.17283110174705 -0.00040780618221
O -0.67013840985622  0.97488206429353  0.00084360025158
N  2.05364575495796  0.44969372758322  0.00005390719668
H  2.72796324436263  1.19372069261852 -0.00093917822196
H  1.05045224910498  0.69308072565330  0.00048654275903
C  2.42833609495362 -0.82234735558077  0.00017006282159
H  3.52245497434968 -0.97283110938845 -0.00040791776328
O  1.67013840993295 -1.77488206236081  0.00084358581880
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formamide_dimer_cyclic.xyzin"

    preprocess_to_enriched_xyz(source, xyzin, cartesian_symmetrization="retain")
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    definition = write_gic_definition_from_oracle_contract(
        xyzin,
        symmetrize=True,
        scientific_path="MINIMUM",
    )

    assert definition.point_group == "C2"
    assert definition.rank == definition.target_rank == 30
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.status == "APPLIED"
    assert Counter(gic.irrep for gic in definition.gics) == Counter({"A": 16, "B": 14})
    validate_frozen_sonic_basis(definition, rank_tolerance=1.0e-7)
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    singular = np.linalg.svd(rows, compute_uv=False)
    assert singular[0] / singular[-1] < 10.0
    atlas = read_oracle_coordinate_atlas_contract(xyzin)
    # Count the authoritative contacts, including promotion to transfer domains,
    # rather than pinning a former provider's duplicate contact count.
    from matrix_chem import read_oracle_sonic_contract
    contract = read_oracle_sonic_contract(xyzin)
    assert atlas.interactions
    assert {item.interaction_id for item in atlas.interactions} == {
        item.contact_id for item in contract.auxiliary_contacts
    }
    assert sum(gic.family == "FRAG_DISTANCE" for gic in definition.gics) < 4


def test_gfn2_water_pseudobond_uses_conditioned_contact_completion(tmp_path: Path) -> None:
    source = tmp_path / "water_dimer_gfn2.xyz"
    source.write_text(
        """6
GFN2-XTB water dimer
O  1.49454125  0.05472292  0.00000019
H  0.53194704 -0.00970570  0.00000035
H  1.82326615 -0.84560404 -0.00000215
O -1.40090920 -0.02613394 -0.00000023
H -1.61165898  0.91030319 -0.00000058
H -2.22986900 -0.50881464  0.00000303
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer_gfn2.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    families = Counter(gic.family for gic in definition.gics)
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    singular = np.linalg.svd(rows, compute_uv=False)

    assert definition.rank == definition.target_rank == 12
    assert definition.fragment_mode == "PSEUDO_BONDS"
    assert families["PSEUDO_BOND_DISTANCE"] == 1
    assert sum(
        families[family]
        for family in (
            "PSEUDO_BOND_DISTANCE",
            "FRAG_DISTANCE",
            "FRAG_TRANSLATION",
            "FRAG_ORIENTATION",
        )
    ) == 6
    assert singular[0] / singular[-1] < 10.0

    output = tmp_path / "water_dimer_gfn2.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        output,
        route="#p hf/sto-3g opt=readallgic",
        g16_compatibility=False,
    )
    assert validate_gaussian_readallgic_input(output, reference_xyzin=xyzin)

    tampered = tmp_path / "water_dimer_gfn2_reordered.gjf"
    lines = output.read_text(encoding="utf-8").splitlines()
    definition_indices = [
        index for index, line in enumerate(lines) if _gaussian_definition(line.strip()) is not None
    ]
    lines[definition_indices[-1]], lines[definition_indices[-2]] = (
        lines[definition_indices[-2]],
        lines[definition_indices[-1]],
    )
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(GaussianInputError, match="canonical native serialization"):
        validate_gaussian_readallgic_input(tampered, reference_xyzin=xyzin)


def test_hysteresis_band_contact_cannot_replace_quaternion_pose(tmp_path: Path) -> None:
    source = (
        ROOT
        / "packages/matrix-oracle/src/matrix_oracle/data/examples/water_dimer.xyz"
    )
    xyzin = tmp_path / "water_dimer_hysteresis.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    sonic = read_oracle_sonic_contract(xyzin)
    uncertain = replace(
        sonic,
        auxiliary_contacts=tuple(
            replace(contact, rho_vdw=0.975)
            for contact in sonic.auxiliary_contacts
        ),
    )
    write_oracle_sonic_contract(xyzin, uncertain)
    write_minimum_coordinate_atlas_contract(xyzin, uncertain)

    definition = write_gic_definition_from_oracle_contract(
        xyzin,
        symmetrize=True,
        scientific_path="MINIMUM",
    )
    atlas = read_oracle_coordinate_atlas_contract(xyzin)

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert definition.pseudo_bonds == ()
    assert sum(gic.family == "FRAG_DISTANCE" for gic in definition.gics) == 1
    assert sum(gic.family == "FRAG_TRANSLATION" for gic in definition.gics) == 2
    assert sum(gic.family == "FRAG_ORIENTATION" for gic in definition.gics) == 3
    assert not any(
        gic.family.startswith("PSEUDO_BOND") for gic in definition.gics
    )
    assert {item.pseudobond_policy for item in atlas.interactions} == {"FORBIDDEN"}
    assert all(
        item.requirement == "FORBIDDEN"
        for item in atlas.candidates
        if item.source_decision_id
    )


def test_asymmetric_carbonyl_contact_uses_lower_condition_same_block_exchange(
    tmp_path: Path,
) -> None:
    source = tmp_path / "asymmetric_carbonyl_water.xyz"
    source.write_text(
        """15
asymmetric carbonyl--water contact completion regression
N   0.71613506  0.97870032 -0.00105915
C   1.86700508  0.22814887  0.00422196
N   1.64127204 -1.13516171  0.00164008
C   0.39449674 -1.68594991 -0.00526935
C  -0.71295026 -0.92529304 -0.01030926
C  -0.59446306  0.51933592 -0.00821663
H   0.84391373  1.98517987  0.00058657
O   2.97454837  0.70129453  0.01052308
H   2.46646545 -1.71813914  0.00544527
H   0.35500889 -2.76502312 -0.00638923
H  -1.70369110 -1.34615678 -0.01527956
O  -1.51593451  1.31184595 -0.01175213
O  -3.86705423 -0.27298912  0.01259271
H  -4.69478127  0.20727449  0.06205250
H  -3.16576495  0.39817946 -0.00162329
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "asymmetric_carbonyl_water.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    primitive_by_id = {
        primitive.identifier: primitive for primitive in definition.primitives
    }
    selected_torsions = {
        primitive_by_id[primitive_id].atoms
        for gic in definition.gics
        if gic.family == "PSEUDO_BOND_TORSION"
        for primitive_id, _coefficient in gic.coefficients
    }
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    singular = np.linalg.svd(rows, compute_uv=False)

    assert definition.point_group == "C1"
    assert definition.rank == definition.target_rank == 39
    # A dihedral and its reversed atom order are the same local measurement.
    # The sparse/domain ordering is now deterministic but may choose either
    # orientation when serializing the primitive support.
    canonical_torsions = {
        min(atoms, tuple(reversed(atoms))) for atoms in selected_torsions
    }
    assert len(canonical_torsions) >= 2
    assert all(12 in atoms and 15 in atoms for atoms in canonical_torsions)
    assert singular[0] / singular[-1] < 100.0
    assert any(
        "SCHEMA=matrix.smith.minimum_domain_partition.v2" in item
        and "L_COMPONENTS=COMPLETE" in item
        for item in definition.semantic_diagnostics
        if item.startswith("MINIMUM_DOMAIN_PARTITION SCHEMA=")
    )
    assert any(
        "EXCHANGES=" in item and not item.endswith("EXCHANGES=NONE")
        for item in definition.semantic_diagnostics
        if item.startswith("MINIMUM_DOMAIN_PARTITION INTRA_SAMPLES=")
    )
    assert any(
        "SUPPORT=" in item and "P026,P027" in item
        for item in definition.semantic_diagnostics
        if item.startswith("MINIMUM_DOMAIN_PARTITION INTER_SAMPLES=")
    )
    selected_linear_modes = {
        primitive_by_id[primitive_id].mode
        for gic in definition.gics
        for primitive_id, _coefficient in gic.coefficients
        if primitive_by_id[primitive_id].function == "L"
    }
    assert selected_linear_modes == {-1, -2}
    output = tmp_path / "asymmetric_carbonyl_water.gjf"
    write_gicforge_gaussian_input(
        xyzin,
        output,
        route="#p hf/sto-3g opt=readallgic",
    )
    assert validate_gaussian_readallgic_input(output, reference_xyzin=xyzin)
    assert np.max(
        np.abs(
            np.asarray(
                read_gaussian_cartesian_input(output).coordinates_angstrom,
                dtype=float,
            )
            - np.asarray(definition.reference_coordinates_angstrom, dtype=float)
        )
    ) == 0.0


def test_fragment_pose_chart_remains_regular_across_ionic_reorientation(
    tmp_path: Path,
) -> None:
    """Regress the planar approach that collapsed the pseudobond angle chart."""

    source = (
        ROOT
        / "benchmarks/link/noncovalent_optimizer_publication/ammonium_nitrate.xyz"
    )
    xyzin = tmp_path / "ammonium_nitrate.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    reoriented = np.asarray(
        (
            (2.362428, -0.013717, 0.003375),
            (0.911886, -0.656155, -0.001622),
            (2.095725, 0.971683, 0.011780),
            (2.936423, -0.174688, -0.823030),
            (2.941139, -0.188148, 0.823282),
            (-0.861566, 0.057965, 0.005455),
            (-2.033788, -0.172133, 0.004320),
            (-0.057471, -1.010816, -0.007259),
            (-0.332642, 1.150146, -0.006089),
        ),
        dtype=float,
    )

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    matrix = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=reoriented).rows,
        dtype=float,
    )
    diagnostics = sonic_condition_diagnostics(matrix, tolerance=1.0e-7)

    assert diagnostics["rank"] == definition.target_rank == 21
    assert diagnostics["condition_number"] < 20.0


def test_cs_aromatic_noncovalent_projector_preserves_local_u_family(tmp_path: Path) -> None:
    source = tmp_path / "uracil_water_cs.xyz"
    source.write_text(
        """15
uracil-water exact Cs regression geometry
N 0.9156365800 0.9644151000 0.0000000000
C -0.4541493000 0.8311867200 0.0000000000
N -0.8750526900 -0.4848532100 0.0000000000
C -0.0160071200 -1.5535812400 0.0000000000
C 1.3183043400 -1.3926727500 0.0000000000
C 1.8792762900 -0.0496448600 0.0000000000
H 1.2611918800 1.9123989100 0.0000000000
O -1.2221677500 1.7657497400 0.0000000000
H -1.8711986500 -0.6149082100 0.0000000000
H -0.4870012600 -2.5246909400 0.0000000000
H 1.9951902900 -2.2298665600 0.0000000000
O 3.0598842000 0.2260438000 0.0000000000
O -3.6173359500 -0.5107335100 0.0000000000
H -2.8574125500 -0.4605696400 -0.7200000000
H -2.8574125500 -0.4605696400 0.7200000000
""",
        encoding="utf-8",
    )
    xyzin = tmp_path / "uracil_water_cs.xyzin"
    definition = _build_frozen_oracle_minimum(source, xyzin)
    primitive_by_id = {primitive.identifier: primitive for primitive in definition.primitives}
    ring_gics = tuple(
        gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT"
    )

    assert definition.point_group == "Cs"
    assert definition.rank == definition.target_rank == 39
    assert Counter(gic.family for gic in definition.gics)["RING_PUCKER_COMPONENT"] == 3
    assert [gic.irrep for gic in ring_gics] == ["A''", "A''", "A''"]
    assert all(
        primitive_by_id[primitive_id].function == "SOOP"
        for gic in ring_gics
        for primitive_id, _coefficient in gic.coefficients
    )
    assert definition.symmetry_diagnostics is not None
    atlas = read_oracle_coordinate_atlas_contract(xyzin)
    required_contacts = tuple(item for item in atlas.interactions if item.pseudobond_policy == "REQUIRED")
    assert definition.fragment_mode == ("PSEUDO_BONDS" if required_contacts else "SPECIAL_COORDINATES")
    assert definition.pseudo_bonds == tuple(
        tuple(sorted((int(item.endpoint_a[1]), int(item.endpoint_b[1])))) for item in required_contacts
    )
    assert sum(
        gic.family.startswith("FRAG_") or gic.family == "PSEUDO_BOND_DISTANCE"
        for gic in definition.gics
    ) == 6
    assert definition.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert definition.symmetry_diagnostics.status in {
        "APPLIED", "APPLIED_PARTITION_QUOTA_RANK_REVEALING",
    }
    assert any(
        record.startswith("RING_PHASE_CHART ")
        and " CHART=RING_CARTESIAN_COMPONENTS " in record
        and " REASON=" in record
        for record in definition.semantic_diagnostics
    )

    output = tmp_path / "uracil_water_cs.gjf"
    write_gicforge_gaussian_input(xyzin, output, route="#p hf/sto-3g opt=readallgic")
    gic_lines = _read_gic_block(output)
    assert any("X(" in line for line in gic_lines)
    assert not any(line.startswith(("QPck", "PhiP")) for line in gic_lines)


def test_minimum_source_torsion_continuation_is_frozen_before_export() -> None:
    coordinates = (
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
    )
    primitive = GICPrimitive("P1", "Tors1", "TORSION", "D", (1, 2, 3, 4))
    gic = FrozenGIC(
        "GIC001",
        "ATorsM001",
        "TORSION",
        "A",
        "P1",
        "LINEAR_COMBINATION",
        (("P1", 1.0),),
    )
    minimum = GICDefinition(
        backend="GIC",
        point_group="C1",
        symmetrize=True,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=coordinates,
        primitives=(primitive,),
        gics=(gic,),
        semantic_diagnostics=("SCIENTIFIC_PATH MINIMUM",),
    )

    frozen = _attach_chart_atlas(minimum)
    continued = frozen.primitives[0]

    assert continued.chart == "PERIODIC_CONTINUATION"
    assert continued.chart_reference_radian == pytest.approx(np.pi, abs=1.0e-15)
    assert evaluate_gic_values(frozen)[0] == pytest.approx(0.0, abs=1.0e-15)
    assert np.array_equal(
        np.asarray(build_gic_b_matrix(minimum).rows),
        np.asarray(build_gic_b_matrix(frozen).rows),
    )
    assert _evaluate_gaussian_gic_expression(
        continued.gaussian_expression(),
        list(coordinates),
        {},
    ) == pytest.approx(0.0, abs=1.0e-15)
    assert _parse_primitive_line(_primitive_line(continued)) == continued


def test_periodic_continuation_cannot_leak_into_transition_state_path() -> None:
    primitive = GICPrimitive(
        "P1",
        "Tors1",
        "TORSION",
        "D",
        (1, 2, 3, 4),
        chart="PERIODIC_CONTINUATION",
        chart_reference_radian=np.pi,
    )
    gic = FrozenGIC(
        "GIC001",
        "ATorsM001",
        "TORSION",
        "A",
        "P1",
        "LINEAR_COMBINATION",
        (("P1", 1.0),),
    )
    transition_state = GICDefinition(
        backend="GIC",
        point_group="C1",
        symmetrize=True,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=(
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, -1.0, 0.0),
        ),
        primitives=(primitive,),
        gics=(gic,),
        semantic_diagnostics=("SCIENTIFIC_PATH TRANSITION_STATE",),
    )

    with pytest.raises(GICForgeContractError, match="only on the MINIMUM path"):
        _attach_chart_atlas(transition_state)
